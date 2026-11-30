import argparse
import ctypes
import fcntl
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG / "repro"))
from branch import OUT, PINS, parent, rebase, digest, require

def config(v):
    p = parent(v)
    c = json.loads(p.with_name("config.json").read_text())
    c.update(outdir=str(OUT/v), epochs=300, lr=2.5e-5, lr_drop_epoch=301,
             early_stopping_patience=101, source_sha256={
                 k:digest(PKG/k) for k in [
                     "repro/train_celeba_camera_variants.py", "src/gmae.py", "src/gmae_camera.py",
                     "repro/train_celeba.py", "repro/branch.py"]})
    return c

def preflight(v):
    import torch
    p = parent(v)
    cp = torch.load(p, map_location="cpu", weights_only=False)
    c = config(v)
    m = json.loads(p.with_name("manifest.json").read_text())
    require(cp["manifest"] == m and not m["test_used"] and m["val_count"]==256
            and digest(Path(c["partition_file"])) == m["partition_sha256"]
            and Path(c["image_dir"]).is_dir(), "data manifest")
    rebase(cp,c,p,OUT/v)
    # Exercise the same PyTorch restore order as the trainer without GPU work.
    param=torch.nn.Parameter(torch.zeros(1))
    opt=torch.optim.AdamW([param], lr=c["lr"])
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,[301],gamma=.5)
    require(len(cp["optimizer"]["param_groups"]) == 1, "optimizer groups")
    opt.param_groups[0]["lr"]=cp["optimizer"]["param_groups"][0]["lr"]
    sched.load_state_dict(cp["scheduler"])
    for epoch in range(201,301):
        require(opt.param_groups[0]["lr"]==c["lr"]==sched.get_last_lr()[0], f"epoch {epoch} LR")
        opt.step()
        sched.step()
    print(json.dumps(dict(variant=v, parent_sha256=PINS[v], epoch_start=201,
                          epoch_end=300, lr=c["lr"], status="parent_and_schedule_verified")))

def visible_uuids():
    # Query logical devices in this allocation without creating a CUDA context.
    lib=ctypes.CDLL("libcuda.so.1")
    def call(fn,*args):
        if getattr(lib,fn)(*args) != 0:
            raise RuntimeError(fn+" failed; use a GPU allocation")
    call("cuInit",0)
    n=ctypes.c_int()
    call("cuDeviceGetCount",ctypes.byref(n))
    result=set()
    for i in range(n.value):
        dev=ctypes.c_int()
        call("cuDeviceGet",ctypes.byref(dev),i)
        raw=(ctypes.c_ubyte*16)()
        call("cuDeviceGetUuid",ctypes.byref(raw),dev)
        result.add("GPU-"+str(uuid.UUID(bytes=bytes(raw))))
    if not result:
        raise RuntimeError("No visible CUDA device")
    return result

def idle():
    def query(arg):
        return subprocess.check_output(["nvidia-smi",arg,"--format=csv,noheader,nounits"],text=True,timeout=20).splitlines()
    busy={s.strip() for s in query("--query-compute-apps=gpu_uuid")}
    result=[]
    for line in query("--query-gpu=uuid,memory.used,memory.free"):
        uid,used,free=(s.strip() for s in line.split(","))
        if uid not in busy and int(used)<1024 and int(free)>=16*1024:
            result.append((int(free),uid))
    return [uid for free,uid in sorted(result,reverse=True)]

def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.open("a+")
    try:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f

def run(v):
    c=config(v); out=OUT/v; p=parent(v)
    variant_lock=lock(OUT/".locks"/(v+".lock"))
    if not variant_lock: raise SystemExit("This variant already has a launcher")
    if (out/"completion.json").exists(): raise SystemExit("Continuation already completed")
    last=out/"last.pt"; resumed=last.exists()
    if not resumed and (out/"metrics.csv").exists():
        raise SystemExit("Incomplete attempt without a checkpoint; inspect before retrying")
    preflight(v)
    visible=visible_uuids()
    print("Waiting for an idle GPU in this allocation.",flush=True)
    while True:
        for gpu in idle():
            if gpu not in visible: continue
            guard=lock(OUT/".gpu_locks"/(gpu+".lock"))
            if guard and gpu in idle(): break
            if guard: guard.close()
        else:
            time.sleep(15)
            continue
        break
    out.mkdir(parents=True,exist_ok=True)
    # Match the parent's training parameters, with only the explicit branch overrides.
    keys="variant image_dir partition_file outdir epochs batch_size precision device memory_fraction threads workers seed val_seed lr lr_drop_epoch lr_drop_factor early_stopping_patience weight_decay val_samples vis_samples log_every save_every camera_dim camera_heads camera_reader_depth camera_trunk_depth camera_iterations camera_mlp_ratio camera_layer_scale_init camera_dropout".split()
    cmd=[sys.executable,"-u",str(PKG/"repro/train_celeba_camera_variants.py"),"--epoch-end-only"]
    for key in keys: cmd += ["--"+key.replace("_","-"),str(c[key])]
    cmd+=["--resume",str(last if resumed else p)]
    if not resumed: cmd+=["--fork-epoch200"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",
             TORCH_HOME="/personal_fast_storage/GMAE/.cache/torch",
             TORCH_EXTENSIONS_DIR="/personal_fast_storage/GMAE/.cache/torch_extensions")
    log=out/"controller.log"
    print("Training log:",log,flush=True)
    with (out/"launches.jsonl").open("a") as f:
        print(json.dumps(dict(time=time.time(),cmd=cmd,gpu=gpu,parent_sha256=PINS[v],
                              lr=c["lr"],epochs=300,phase_best_reset=True)),file=f)
    with log.open("a") as f:
        return subprocess.call(cmd,cwd=PKG,env=env,stdout=f,stderr=subprocess.STDOUT)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=list(PINS))
    parser.add_argument("--check-only",action="store_true")
    a=parser.parse_args()
    if a.check_only:
        for v in ([a.variant] if a.variant else PINS): preflight(v)
    elif a.variant: sys.exit(run(a.variant))
    else: parser.error("--variant is required for training")
