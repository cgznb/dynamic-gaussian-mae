#!/usr/bin/env python3
"""Real-renderer joint CUDA capacity checks, never a training result.

Runs two optimizer updates per case with the exact physical batch and gradient
accumulation. The first forces every base to 1024 Gaussians. The second forces
a near-capacity base plus the longest trained prefix and 1024-point candidate
renders while both reconstruction and shared-feature graphs remain live.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from launch_joint import Controller, digest_file, process_identity, read_json, write_json, now


@contextmanager
def force_counts(backbone, total):
    import torch
    from src.intensity_gmae import bounded_poisson_statistics, bounded_poisson_log_prob, largest_remainder_counts
    original = backbone.sample_counts

    def forced(rates, count_mode="sample", generator=None):
        totals = torch.full((len(rates),), total, dtype=torch.long, device=rates.device)
        counts = largest_remainder_counts(rates.detach(), totals)
        _, _, expected = bounded_poisson_statistics(rates, backbone.max_gaussians)
        probability = bounded_poisson_log_prob(rates, counts, backbone.max_gaussians)
        return counts, totals, probability, expected

    backbone.sample_counts = forced
    try:
        yield
    finally:
        backbone.sample_counts = original


@contextmanager
def force_longest_prefix(rounds):
    import torch
    original = torch.randint

    def forced(*args, **kwargs):
        # Joint gain_training_aux samples only this scalar depth with high=rounds.
        if len(args) >= 2 and args[0] == max(rounds, 1) and args[1] == (1,):
            return torch.full((1,), max(rounds - 1, 0), dtype=kwargs.get("dtype", torch.long),
                              device=kwargs.get("device", "cpu"))
        return original(*args, **kwargs)

    torch.randint = forced
    try:
        yield
    finally:
        torch.randint = original


def profile(args):
    import torch
    from training import train_joint as runner
    plan = read_json(args.plan)
    controller = Controller(Path(args.plan).parent)
    controller.verify_sources()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        raise ValueError("Profile must be bound to the admitted physical GPU UUID")
    if torch.cuda.device_count() != 1:
        raise ValueError("Profile requires exactly one UUID-bound visible CUDA device")
    train_args = runner.arguments(plan["training_command"][3:])
    if train_args.device != "cuda:0" or train_args.precision != "bf16":
        raise ValueError("Profile expects the sealed BF16 single-GPU recipe")
    torch.set_num_threads(train_args.threads)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(train_args.memory_fraction, 0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(train_args.seed)
    torch.cuda.manual_seed_all(train_args.seed)
    if not torch.cuda.is_bf16_supported():
        raise ValueError("Selected GPU does not support the sealed BF16 recipe")
    splits = runner.parse_partitions(train_args.partition_file)
    dataset = runner.CelebA(train_args.image_dir, splits[0][:train_args.batch_size])
    images = torch.stack([dataset[index] for index in range(len(dataset))]).to("cuda:0")
    model = runner.build_model(train_args).to("cuda:0").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_args.lr,
        betas=tuple(train_args.optimizer_betas), weight_decay=train_args.weight_decay)
    baseline = dict(value=0., updates=0)
    total = train_args.max_gaussians
    near = total - train_args.gain_block_size * max(train_args.gain_max_rounds, 1)
    if near <= 0:
        raise ValueError("Capacity cannot fit the complete gain append trajectory")
    cases = []
    started = time.monotonic()
    for name, base_total in [("max_capacity_1024", total), ("append_trajectory_near_capacity", near)]:
        torch.cuda.reset_peak_memory_stats(0)
        updates = []
        for update in range(plan["profile"]["steps_per_case"]):
            optimizer.zero_grad(set_to_none=True)
            objective_sum, gain_sum, valid_sum = 0., 0., 0.
            rewards = []
            with force_counts(model.backbone, base_total), force_longest_prefix(train_args.gain_max_rounds):
                for _ in range(train_args.gradient_accumulation):
                    with runner.autocast(train_args):
                        auxiliary = model(images, 150., .15, return_aux=True, count_mode="sample")
                        main, _ = runner.count_objective(auxiliary, train_args, baseline)
                        loss = main + train_args.gain_loss_weight * auxiliary["gain_loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite joint capacity objective")
                    if not torch.equal(auxiliary["counts"], torch.full_like(auxiliary["counts"], base_total)):
                        raise ValueError("Capacity count forcing did not reach the requested worst case")
                    if name == "append_trajectory_near_capacity":
                        if int(auxiliary["gain_rollout_depth"]) != max(train_args.gain_max_rounds - 1, 0):
                            raise ValueError("The longest gain prefix was not exercised")
                        if int(auxiliary["gain_valid_candidates"]) != len(images) * min(train_args.gain_candidates_per_state, math.prod(train_args.intensity_grid)):
                            raise ValueError("Near-capacity candidate renders were not all exercised")
                    (loss / train_args.gradient_accumulation).backward()
                    objective_sum += float(loss.detach()) / train_args.gradient_accumulation
                    gain_sum += float(auxiliary["gain_loss"].detach()) / train_args.gradient_accumulation
                    valid_sum += float(auxiliary["gain_valid_candidates"])
                    rewards.append(auxiliary["reconstruction_loss_per_image"].detach())
                    del auxiliary, loss, main
            torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            gradients = {prefix: runner.parameter_gradient_norm(model, prefix) for prefix in (
                "backbone.encoder.", "backbone.intensity_head.", "backbone.intensity_reader.",
                "backbone.query_reader.", "gain_predictor.")}
            required = ["backbone.encoder.", "backbone.intensity_head.", "backbone.query_reader."]
            if name == "append_trajectory_near_capacity":
                required += ["backbone.intensity_reader.", "gain_predictor."]
            if any(not math.isfinite(value) for value in gradients.values()) or any(gradients[key] <= 0 for key in required):
                raise FloatingPointError(f"Missing/nonfinite joint gradients: {gradients}")
            optimizer.step()
            runner.update_baseline(baseline, torch.cat(rewards), train_args.baseline_decay)
            if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
                raise FloatingPointError("Nonfinite parameter after joint capacity optimizer step")
            updates.append(dict(update=update + 1, objective=objective_sum, gain_loss=gain_sum,
                                valid_candidate_labels=valid_sum, gradient_norms=gradients))
        # Closed-loop validation uses FP32 and its own near-capacity candidates.
        with force_counts(model.backbone, near), torch.no_grad():
            validation = model.evaluate_batch(images, count_cost=train_args.count_cost,
                                              reference_budget=train_args.reference_budget)
            if not torch.isfinite(validation["final_mse"]).all():
                raise FloatingPointError("Nonfinite closed-loop validation capacity check")
        torch.cuda.synchronize(0)
        cases.append(dict(name=name, forced_base_count=base_total, maximum_candidate_count=total,
            longest_prefix=train_args.gain_max_rounds - 1, physical_batch=train_args.batch_size,
            gradient_accumulation=train_args.gradient_accumulation, effective_batch=train_args.batch_size * train_args.gradient_accumulation,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(0), peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
            updates=updates, real_closed_loop_validation=True))
    return dict(status="passed", finished_at=now(), execution_kind="real_cuda_joint_capacity_profile",
        experiment_results=False, training_completed=False, checkpoint_written=False,
        gpu_uuid=args.gpu_uuid, gpu_name=torch.cuda.get_device_name(0), visible_gpu_count=torch.cuda.device_count(),
        child=process_identity(os.getpid()), source_seal_sha256=plan["source_seal_sha256"],
        training_command_sha256=plan["training_command_sha256"], precision=train_args.precision,
        memory_fraction=train_args.memory_fraction, finite_forward_backward_optimizer=True, cases=cases,
        elapsed_seconds=time.monotonic() - started, joint_shared_feature_gradients_checked=True,
        boundary="Fresh ephemeral model and actual renderer; no experiment checkpoint; no convergence or quality claim")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Capacity profile output already exists; a fresh profile path is required")
    return args


def main():
    args = arguments()
    try:
        receipt = profile(args)
    except BaseException as error:
        write_json(args.output, dict(status="failed", failed_at=now(), error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc(), gpu_uuid=args.gpu_uuid,
            experiment_results=False, training_completed=False, checkpoint_written=False))
        raise
    write_json(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
