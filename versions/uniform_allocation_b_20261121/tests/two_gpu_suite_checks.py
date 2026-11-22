#!/usr/bin/env python3
"""CPU subprocess checks for the two independent early-stopping stage chains."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_spatial_stages as controller
import two_gpu_suite as suite

FAKE_WORKER = r'''
import argparse, hashlib, json, os, sys, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--mode',required=True)
p.add_argument('--stage',required=True)
p.add_argument('--model-stage',required=True)
p.add_argument('--outdir',required=True)
p.add_argument('--epochs',type=int,default=20)
p.add_argument('--early-stop-patience',type=int,default=2)
p.add_argument('--starting-epoch',type=int,default=0)
p.add_argument('--continue-from')
p.add_argument('--continue-best-from')
p.add_argument('--transfer-from')
p.add_argument('--teacher-checkpoint')
p.add_argument('--checkpoint')
p.add_argument('--resume')
p.add_argument('--joint-s12-from-scratch',action='store_true')
p.add_argument('--from-scratch',action='store_true')
p.add_argument('--profile-receipt')
p.add_argument('--gpu-uuid')
p.add_argument('--source-seal-sha256')
p.add_argument('--command-sha256')
p.add_argument('--fail',action='store_true')
p.add_argument('--pause',type=float,default=0.)
a=p.parse_args()
d=Path(a.outdir)
d.mkdir(parents=True,exist_ok=True)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
with (d.parent/'launches.jsonl').open('a') as f:
 f.write(json.dumps(dict(mode=a.mode,stage=a.stage,cuda=os.environ.get('CUDA_VISIBLE_DEVICES')))+'\n')
if a.mode=='profile':
 Path(a.profile_receipt).parent.mkdir(parents=True,exist_ok=True)
 r=dict(status='passed',execution_kind='worst_case_capacity_profile',stage=a.stage,model_stage=a.model_stage,
   gpu_uuid=a.gpu_uuid,source_seal_sha256=a.source_seal_sha256,command_sha256=a.command_sha256,
   required_free_bytes=2**31,peak_allocated_bytes=2**20,peak_reserved_bytes=2**20,
   finite_forward_backward_optimizer=True,checkpoint_written=False,experiment_results=False,
   source_checkpoint_used=not a.from_scratch,source_checkpoint_unchanged=True if a.checkpoint else None,
   source_checkpoint_sha256=sha(a.checkpoint) if a.checkpoint else None,
   source_sha256={'fake_worker.py':sha(__file__)},
   max_gaussians=1024,batch_size=4 if a.model_stage!='gain' else 8,
   gradient_accumulation=8 if a.model_stage!='gain' else 1,
   profile=dict(optimizer_state_entries=3,steps=[dict(step=i,gradient_norms={'encoder.':1.}) for i in (1,2)],
     validation=dict(finite=True),optimization_updates_discarded=True,forced_total=1024))
 Path(a.profile_receipt).write_text(json.dumps(r))
else:
 time.sleep(a.pause)
 if a.fail: raise SystemExit(7)
 parent=a.continue_from or a.transfer_from or a.teacher_checkpoint
 (d/'observed.json').write_text(json.dumps(dict(parent=parent,
    parent_content=Path(parent).read_text() if parent else None,resume=a.resume,
    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))))
 (d/'last.pt').write_bytes(('last_'+a.stage).encode())
 (d/'best.pt').write_bytes(('best_'+a.stage).encode())
 epoch=a.starting_epoch+a.early_stop_patience
 r=dict(status='completed',execution_kind='full_selected_training',next_batch=0,step=epoch*2,
   completed=True,epoch=epoch,full_epochs_completed=epoch,requested_epochs=a.epochs,
   early_stopped=True,termination_reason='early_stopping',model_stage=a.model_stage,
   early_stopping=dict(format_version=1,patience=a.early_stop_patience,min_delta=0.,best=.1,
     bad_epochs=a.early_stop_patience,last_epoch=epoch,best_epoch=None),
   checkpoint=str(d/'last.pt'),checkpoint_sha256=sha(d/'last.pt'))
 (d/'completion.json').write_text(json.dumps(r))
'''


def rejected(call, contains):
    try:
        call()
    except (ValueError, RuntimeError) as error:
        assert contains in str(error), str(error)
        return
    raise AssertionError(f"Expected rejection: {contains}")


def fixtures(base, *, fail=False, pause=0.):
    source = base / "source"
    source.mkdir(parents=True)
    script = source / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    inventory = base / "inventory.json"
    devices = [dict(index=i, uuid=f"GPU-CPU-SUITE-{i}", name="synthetic CPU fixture",
        total_bytes=100*2**30, free_bytes=95*2**30, utilization_percent=0,
        compute_processes=[]) for i in (0, 1)]
    controller.write_json(inventory, devices)
    plans = []
    for chain, gpu in zip(suite.NAMES, devices):
        session = base / chain
        session.mkdir()
        initial = session / "parent.pt"
        initial.write_text("original_s1_last")
        random_root = chain == suite.NAMES[1]
        names = [("joint_s12", "dual_ca", 0), ("s3", "gain", 0)] if random_root else [
            ("s1_continue", "intensity_ca", 2), ("s2", "dual_ca", 0), ("s3", "gain", 0)]
        stages = []
        for index, (name, model_stage, starting_epoch) in enumerate(names):
            gain = model_stage == "gain"
            command = [sys.executable, str(script), "--mode", "train", "--stage", name,
                "--model-stage", model_stage, "--outdir", "{outdir}",
                "--epochs", "20", "--early-stop-patience", "2", "--starting-epoch", str(starting_epoch)]
            if pause:
                command += ["--pause", str(pause)]
            if gain:
                command += ["--teacher-checkpoint", "{parent_checkpoint}"]
            elif index == 0 and random_root:
                command += ["--joint-s12-from-scratch"]
            else:
                command += ["--continue-from" if index == 0 else "--transfer-from", "{parent_checkpoint}"]
            if fail and not random_root and index == 0:
                command += ["--fail"]
            prof = [sys.executable, str(script), "--mode", "profile", "--stage", name,
                "--model-stage", model_stage, "--outdir", str(session / "profiles"),
                "--profile-receipt", "{profile_receipt}", "--gpu-uuid", "{gpu_uuid}",
                "--source-seal-sha256", "{source_seal_sha256}", "--command-sha256", "{command_sha256}"]
            prof += ["--from-scratch"] if random_root and index == 0 else ["--checkpoint", "{parent_checkpoint}"]
            stages.append(dict(name=name, kind="gain" if gain else "dynamic", model_stage=model_stage,
                outdir=str(session/name), expected_epochs=20, expected_steps=40, starting_epoch=starting_epoch,
                early_stop_patience=2, minimum_free_bytes=2**30, command=command, profile_command=prof,
                profile_receipt=str(session/"profiles"/f"{name}.json"),
                freeze_best_to=str(session/"parents"/f"{name}_best.pt")))
        plan = dict(schema_version=1, python=sys.executable, snapshot_root=str(source),
            gpu=dict(index=gpu["index"],uuid=gpu["uuid"]), expected_gpu_count=2,
            require_idle_gpu=True, strict_capacity_receipt=True,
            gpu_lock_path=str(base/f"{gpu['uuid']}.lock"), poll_seconds=.01,
            source_sha256={"fake_worker.py":controller.digest_file(script)},
            parent=dict(kind="random",seed=44) if random_root else
                dict(kind="checkpoint",checkpoint=str(initial),sha256=controller.digest_file(initial)),
            environment=dict(CUDA_VISIBLE_DEVICES="{gpu_uuid}"), stages=stages)
        controller.write_json(session/"plan.json",plan)
        plans.append(plan)
    return inventory, devices, plans


def launch(session, inventory, *, quiet=False):
    return subprocess.Popen([sys.executable, str(ROOT/"scripts/run_spatial_stages.py"), "--session",str(session),
        "--run","--test-mode","--test-inventory",str(inventory)],
        stdout=subprocess.DEVNULL if quiet else subprocess.PIPE,
        stderr=subprocess.DEVNULL if quiet else subprocess.PIPE,text=True)


def lifecycle_checks(base):
    inventory, devices, plans = fixtures(base)
    processes=[launch(base/chain,inventory) for chain in suite.NAMES]
    for chain, plan, child in zip(suite.NAMES,plans,processes):
        stdout,stderr=child.communicate(timeout=20)
        assert child.returncode==0,(stdout,stderr)
        session=base/chain
        state=controller.read_json(session/"status.json")
        assert state["status"]=="completed" and state["completed"]
        assert len(state["stages_done"])==len(plan["stages"])
        for index,stage in enumerate(plan["stages"]):
            receipt=controller.read_json(Path(stage["outdir"])/"completion.json")
            assert receipt["early_stopped"] and receipt["full_epochs_completed"]<stage["expected_epochs"]
            observed=controller.read_json(Path(stage["outdir"])/"observed.json")
            assert observed["cuda_visible_devices"]==plan["gpu"]["uuid"]
            if index:
                assert observed["parent_content"]=="best_"+plan["stages"][index-1]["name"]
            assert Path(stage["freeze_best_to"]).read_text()=="best_"+stage["name"]
        launches=(session/"launches.jsonl").read_text()
        rerun=launch(session,inventory)
        stdout,stderr=rerun.communicate(timeout=20)
        assert rerun.returncode==0,(stdout,stderr)
        assert (session/"launches.jsonl").read_text()==launches,"Completed rerun launched duplicate work"

    session=base/suite.NAMES[0]
    instance=controller.StageController(session,test_inventory=inventory)
    stage=plans[0]["stages"][0]
    path=Path(stage["outdir"])/"completion.json"
    valid=controller.read_json(path)
    corrupt=dict(valid,execution_kind="bounded_training_probe")
    controller.write_json(path,corrupt)
    rejected(lambda:instance.completed_receipt(stage),"bounded probe")
    corrupt=dict(valid,early_stopping=dict(valid["early_stopping"],bad_epochs=1))
    controller.write_json(path,corrupt)
    rejected(lambda:instance.completed_receipt(stage),"Invalid early-stopping")
    controller.write_json(path,dict(valid,next_batch=1))
    rejected(lambda:instance.completed_receipt(stage),"inside an epoch")
    controller.write_json(path,dict(valid,step=valid["step"]-1))
    rejected(lambda:instance.completed_receipt(stage),"counts disagree")
    controller.write_json(path,dict(valid,checkpoint_sha256="bad"))
    rejected(lambda:instance.completed_receipt(stage),"checkpoint hash")
    controller.write_json(path,valid)
    profile_path=Path(stage["profile_receipt"])
    valid_profile=controller.read_json(profile_path)
    unchanged_launches=(session/"launches.jsonl").read_text()
    for corrupt, message in [
            (dict(valid_profile,finite_forward_backward_optimizer=False),"complete finite real-model"),
            (dict(valid_profile,source_sha256={"fake_worker.py":"wrong"}),"source hashes disagree"),
            (dict(valid_profile,required_free_bytes=2**50),"full available task budget")]:
        controller.write_json(profile_path,corrupt)
        try:
            rejected(lambda:instance.profile(stage,instance.initial_parent,
                instance.expand_command(stage,instance.initial_parent)),message)
        finally:
            instance.release_gpu()
    controller.write_json(profile_path,valid_profile)
    assert (session/"launches.jsonl").read_text()==unchanged_launches


def failure_and_admission_checks(base):
    inventory,devices,plans=fixtures(base,fail=True)
    session=base/suite.NAMES[0]
    child=launch(session,inventory)
    stdout,stderr=child.communicate(timeout=20)
    assert child.returncode!=0
    state=controller.read_json(session/"status.json")
    assert state["status"]=="failed" and "s1_continue exited with code 7" in state["error"]
    assert not (session/"s2").exists(),"Failed training advanced to next stage"
    launches=(session/"launches.jsonl").read_text()
    rerun=launch(session,inventory)
    rerun.communicate(timeout=20)
    assert rerun.returncode!=0 and (session/"launches.jsonl").read_text()==launches

    waiting=base/suite.NAMES[1]
    devices[1]["compute_processes"]=[dict(pid=12345,uuid=devices[1]["uuid"],used_memory_bytes=2**30)]
    controller.write_json(inventory,devices)
    instance=controller.StageController(waiting,test_inventory=inventory)
    class StopWaiting(Exception): pass
    with patch.object(controller.time,"sleep",side_effect=StopWaiting):
        try: instance.acquire_gpu(plans[1]["stages"][0])
        except StopWaiting: pass
        else: raise AssertionError("Busy GPU was admitted")
    state=controller.read_json(waiting/"status.json")
    assert state["status"]=="waiting_for_resources" and state["waiting_reason"]=="gpu_has_existing_compute_jobs"
    assert state["child"] is None and instance.gpu_lock is None
    assert not (waiting/"joint_s12").exists()
    with patch.object(suite,"gpu_inventory",return_value=devices[:1]):
        rejected(suite.inventory_two,"exactly 2")
    with patch.object(suite,"gpu_inventory",return_value=[devices[0],dict(devices[1],uuid=devices[0]["uuid"])]):
        rejected(suite.inventory_two,"exactly 2")


def profile_source_subset_checks(base):
    """A profile may omit sealed controller-only sources from its receipt."""
    inventory,devices,plans=fixtures(base)
    session=base/suite.NAMES[0]
    plan=plans[0]
    controller_only=Path(plan["snapshot_root"])/"controller_only.py"
    controller_only.write_text("# controller-only source\n")
    plan["source_sha256"]["controller_only.py"]=controller.digest_file(controller_only)
    plan["profile_source_sha256"]={"fake_worker.py":plan["source_sha256"]["fake_worker.py"]}
    controller.write_json(session/"plan.json",plan)
    instance=controller.StageController(session,test_inventory=inventory)
    stage=plan["stages"][0]
    try:
        instance.profile(stage,instance.initial_parent,
            instance.expand_command(stage,instance.initial_parent))
    finally:
        instance.release_gpu()
    receipt=controller.read_json(stage["profile_receipt"])
    assert receipt["status"]=="passed"


def command_plan_checks(base):
    args=suite.arguments(["--outdir",str(base/"output"),"--poll-seconds",".01"])
    spec=dict(python=sys.executable,train_images=162770,image_dir="/data/images",partition_file="/data/partition.txt")
    seal=dict(source_sha256={"dummy.py":"abc"},parent_sha256={"parents/s1_50ep/last.pt":"last",
        "parents/s1_50ep/best.pt":"best"})
    plans=[suite.build_plan(args,spec,seal,dict(index=i,uuid=f"GPU-fixture-{i}"),chain)
        for i,chain in enumerate(suite.NAMES)]
    first=plans[0]["stages"][0]
    assert first["starting_epoch"]==0 and first["expected_epochs"]==200
    assert "--continue-from" not in first["command"] and "--continue-best-from" not in first["command"]
    assert first["command"][first["command"].index("--min-lr")+1]=="0.0001"
    assert len(plans[0]["stages"])==1 and len(plans[1]["stages"])==1
    assert [plan["stages"][0]["fixed_gaussians"] for plan in plans]==[512,1024]
    assert all(plan["parent"]==dict(kind="random",seed=44) for plan in plans)
    joint=plans[1]["stages"][0]
    assert plans[1]["parent"]==dict(kind="random",seed=44)
    assert joint["model_stage"]=="dual_ca" and "--joint-s12-from-scratch" in joint["command"]
    assert "--from-scratch" in joint["profile_command"] and "--checkpoint" not in joint["profile_command"]
    for plan in plans:
        assert plan["expected_gpu_count"]==2 and plan["require_idle_gpu"]
        for stage in plan["stages"]:
            command=stage["command"]
            assert command[command.index("--epochs")+1]=="200"
            assert command[command.index("--early-stop-patience")+1]=="10"
            assert command[command.index("--warmup-epochs")+1]=="0"
            assert stage["expected_epochs"]==200 and stage["early_stop_patience"]==10
            assert command[command.index("--lr")+1]=="0.0001"
            assert command[command.index("--min-lr")+1]=="0.0001"


def supervisor_checks(base, *, fail=False, adopt=False):
    inventory,devices,plans=fixtures(base,fail=fail,pause=.15 if adopt else 0.)
    args=suite.arguments(["--outdir",str(base),"--poll-seconds",".01"])
    seal=dict(source_sha256=plans[0]["source_sha256"])
    original_popen=subprocess.Popen
    workers=[]
    if adopt:
        workers=[launch(base/name,inventory,quiet=True) for name in suite.NAMES]
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            states=[controller.read_json(base/name/"status.json") if (base/name/"status.json").exists() else {}
                for name in suite.NAMES]
            if all(state.get("status")=="running" and state.get("child") for state in states):
                break
            time.sleep(.01)
        else:
            raise AssertionError("CPU workers did not become adoptable")
    def start_cpu_worker(command,**kwargs):
        if adopt:
            raise AssertionError("Supervisor duplicated an existing live controller")
        assert str(ROOT/"scripts/run_spatial_stages.py") in command
        return original_popen([*command,"--test-mode","--test-inventory",str(inventory)],**kwargs)
    def verifier(session):
        return controller.StageController(session,test_inventory=inventory)
    with patch.object(suite,"prepare",return_value=plans), \
            patch.object(suite.subprocess,"Popen",side_effect=start_cpu_worker), \
            patch.object(suite,"StageController",side_effect=verifier):
        code=suite.supervise(args,{},seal,devices)
    assert code==(1 if fail else 0)
    state=controller.read_json(base/"suite_status.json")
    assert state["status"]==("failed" if fail else "completed")
    assert state["expected_gpu_count"]==2 and len(state["gpu_bindings"])==2
    for worker in workers:
        stdout,stderr=worker.communicate(timeout=10)
        assert worker.returncode==0,(stdout,stderr)
    if not fail and not adopt:
        before=[(base/name/"launches.jsonl").read_text() for name in suite.NAMES]
        with patch.object(suite,"prepare",return_value=plans), \
                patch.object(suite.subprocess,"Popen",side_effect=start_cpu_worker), \
                patch.object(suite,"StageController",side_effect=verifier):
            assert suite.supervise(args,{},seal,devices)==0
        after=[(base/name/"launches.jsonl").read_text() for name in suite.NAMES]
        assert before==after,"Supervisor rerun duplicated completed training"


def main():
    with tempfile.TemporaryDirectory(prefix="gmae_two_gpu_suite_cpu_") as temporary:
        base=Path(temporary)
        command_plan_checks(base/"plans")
        lifecycle_checks(base/"lifecycle")
        failure_and_admission_checks(base/"failed")
        profile_source_subset_checks(base/"profile_source_subset")
        supervisor_checks(base/"supervisor")
        supervisor_checks(base/"supervisor_failure",fail=True)
        supervisor_checks(base/"supervisor_adoption",adopt=True)
    print("CPU two-GPU suite checks passed: 3+2 lifecycle, early-stop transitions, immutable best parents, idle admission, failures and idempotency")


if __name__=="__main__":
    main()
