#!/usr/bin/env python3
"""Bounded full-model CUDA capacity profiles; these are not experiment results.

Dynamic S1/S2 force max_gaussians; fixed-count B uses its exact configured K.
Both execute the real renderer,
count objective, backward and AdamW. Gain uses a frozen full S2 at the largest
multi-round state, four independent real candidates, and head-only optimization.
No checkpoint is written or changed; only the requested JSON receipt is saved.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.intensity_gmae import (bounded_poisson_log_prob, bounded_poisson_statistics,
                                largest_remainder_counts)
from src.gain_controller import append_cell_block
from src.gain_predictor import ReconstructionGainPredictor
from training.checkpoint_loading import (MODEL_FORMAT_VERSION, load_model_initialization,
                                          read_checkpoint, sha256)
from training.gain_supervision import supervise_candidates
from training.train_dynamic import (MODEL_CONFIG, SOURCE_FILES, CelebA, atomic_json,
    build_model, count_objective, parameter_gradient_norm, parse_partitions,
    reader_configuration, utc_now)
from training.train_gain import teacher_fingerprint


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("intensity_ca", "dual_ca", "gain"), required=True)
    initialization = parser.add_mutually_exclusive_group(required=True)
    initialization.add_argument("--checkpoint", type=Path)
    initialization.add_argument("--from-scratch", action="store_true",
        help="Construct the complete S1 or joint S1+S2 model with fresh seeded initialization and no checkpoint")
    for name in ("image-dir", "partition-file", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--gradient-accumulation", type=int, default=1,
                        help="Microbatches per optimizer update; effective batch=batch-size*accumulation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--max-gaussians", type=int, default=1024)
    parser.add_argument("--fixed-gaussians", type=int)
    parser.add_argument("--allocation-mode", choices=("learned", "uniform"), default="learned")
    parser.add_argument("--count-cost", type=float, default=.001)
    parser.add_argument("--gain-block-size", type=int, default=8)
    parser.add_argument("--gain-max-rounds", type=int, default=4)
    parser.add_argument("--gain-candidates", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--gpu-uuid", help="Expected physical GPU UUID; mismatches abort")
    parser.add_argument("--profile-name", help="Receipt stage label, for example s1/s2/s3")
    parser.add_argument("--source-seal-sha256")
    parser.add_argument("--command-sha256")
    args = parser.parse_args(argv)
    if args.fixed_gaussians is not None and (not 1 <= args.fixed_gaussians <= args.max_gaussians
            or args.count_cost != 0 or args.stage != "dual_ca" or not args.from_scratch):
        parser.error("Fixed-count profile requires valid K, cost0 and a fresh dual_ca model")
    if not math.isfinite(args.count_cost) or args.count_cost < 0:
        parser.error("--count-cost must be finite and nonnegative")
    if args.batch_size is None:
        args.batch_size = 8 if args.stage == "gain" else 32
    if args.from_scratch and args.stage not in {"intensity_ca", "dual_ca"}:
        parser.error("--from-scratch requires intensity_ca or dual_ca; gain requires a trained S2 teacher")
    for name in ("batch_size", "gradient_accumulation", "max_gaussians", "steps", "threads", "gain_block_size",
                 "gain_max_rounds", "gain_candidates"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.steps < 2:
        parser.error("--steps must be at least 2 to exercise populated AdamW state")
    if not math.isfinite(args.memory_fraction) or not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be finite and in (0,1]")
    if not args.device.startswith("cuda"):
        parser.error("This full-model capacity check requires a CUDA device")
    if args.stage == "gain" and args.max_gaussians < args.gain_block_size * args.gain_max_rounds:
        parser.error("Gain profile capacity must fit its complete append trajectory")
    if args.stage == "gain" and args.gradient_accumulation != 1:
        parser.error("Gain capacity profiles currently require gradient-accumulation=1")
    if args.output.exists():
        parser.error("--output already exists; choose a fresh profile receipt")
    return args


def model_arguments(args, stage):
    return argparse.Namespace(model_stage=stage, intensity_grid=[8, 8],
        initial_expected_count=512., max_gaussians=args.max_gaussians,
        fourier_bands=4, reader_heads=8, reader_depth=1,
        reader_chunk_size=128, reader_dropout=0., reader_ffn_ratio=4.,
        fixed_gaussians=getattr(args, "fixed_gaussians", None),
        allocation_mode=getattr(args, "allocation_mode", "learned"))


def build_profile_model(args):
    """Strictly load source tensors; capacity-only conversions stay in memory."""
    if args.from_scratch:
        if args.stage not in {"intensity_ca", "dual_ca"} or args.checkpoint is not None:
            raise ValueError("Fresh initialization requires S1 or joint S1+S2 and no checkpoint")
        model = build_model(model_arguments(args, args.stage))
        return model, dict(initialization="random", initialization_seed=args.seed,
            from_scratch=True, source_stage=None, source_checkpoint_sha256=None,
            target_stage=args.stage, capacity_initialization_only=True,
            inherited_optimizer=False, inherited_rng=False, inherited_step=False,
            inherited_scheduler=False, loaded_keys=[],
            newly_initialized_keys=sorted(model.state_dict()),
            note="Complete fresh spatial model; no checkpoint was opened or transferred")
    checkpoint, fingerprint = read_checkpoint(args.checkpoint)
    source_stage = checkpoint.get("model_stage", checkpoint.get("config", {}).get("model_stage", "legacy"))
    target_stage = "dual_ca" if args.stage == "gain" else args.stage
    if source_stage not in {"legacy", "intensity_ca", "dual_ca"}:
        raise ValueError(f"Unsupported profile source stage: {source_stage}")
    if args.stage == "intensity_ca" and source_stage not in {"legacy", "intensity_ca"}:
        raise ValueError("S1 capacity profile requires a legacy transfer parent or same-stage S1 checkpoint")
    if source_stage == "legacy":
        model = build_model(model_arguments(args, "intensity_ca"))
        lineage = load_model_initialization(model, args.checkpoint, mode="transfer",
                                             target_stage="intensity_ca")
        if target_stage == "dual_ca":
            model.query_reader = copy.deepcopy(model.intensity_reader)
            model.model_stage = "dual_ca"
            lineage["capacity_only_reader_copy"] = "intensity_reader -> independent query_reader"
    else:
        if checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("Spatial capacity source uses a different model format")
        build_args = model_arguments(args, target_stage)
        model = build_model(build_args)
        intensity_config = dict(intensity_grid=[8, 8], initial_expected_count=512.,
                                max_gaussians=args.max_gaussians, fourier_bands=4)
        source_intensity_config = checkpoint.get("config", {}).get("intensity_model", {})
        if "allocation_mode" in source_intensity_config:
            intensity_config["allocation_mode"] = args.allocation_mode
        elif args.allocation_mode != "learned":
            raise ValueError("Uniform profile requires a source checkpoint with allocation_mode metadata")
        target_config = dict(model=MODEL_CONFIG, intensity_model=intensity_config,
            reader_config=reader_configuration(build_args))
        for key, value in target_config.items():
            if checkpoint.get("config", {}).get(key) != value:
                raise ValueError(f"Full-model profile source configuration differs: {key}")
        if source_stage == "intensity_ca" and target_stage == "dual_ca":
            lineage = load_model_initialization(model, args.checkpoint, mode="transfer",
                target_stage="dual_ca", target_config=target_config)
        elif source_stage == target_stage:
            model.load_state_dict(checkpoint["model"], strict=True)
            lineage = dict(initialization="strict_model_state_only",
                           inherited_optimizer=False, inherited_rng=False)
        else:
            raise ValueError("Profile source cannot be transferred backward across stages")
    if sha256(args.checkpoint) != fingerprint:
        raise ValueError("Profile parent changed while constructing the model")
    return model, {**lineage, "source_stage": source_stage,
        "capacity_initialization_only": True, "source_checkpoint_sha256": fingerprint,
        "target_stage": target_stage,
        "note": "Reader conversion is for capacity only; no training or efficacy is implied"}


def device_uuid(device):
    value = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if value is not None:
        return str(value)
    # Account for CUDA's local-to-physical mapping before querying NVML indices.
    index = device.index if device.index is not None else torch.cuda.current_device()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        selector = visible.split(",")[index].strip() if visible else str(index)
        return subprocess.check_output(["nvidia-smi", "-i", selector,
            "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=10).strip()
    except (OSError, IndexError, subprocess.SubprocessError):
        return "unavailable"


def real_batches(args, device):
    splits = parse_partitions(args.partition_file)
    training_batch = args.batch_size * args.gradient_accumulation
    selected = {"training": splits[0][:training_batch], "validation": splits[1][:args.batch_size]}
    batches = {}
    for label, names in selected.items():
        wanted = training_batch if label == "training" else args.batch_size
        if len(names) != wanted:
            raise ValueError(f"Not enough official {label} images for the requested batch")
        dataset = CelebA(args.image_dir, names)
        batches[label] = torch.stack([dataset[index] for index in range(len(dataset))]).to(device)
    return batches, selected


def fixed_visible_indices(model, args, device):
    patches = math.prod(model.image_size) // math.prod(model.patch_size)
    visible = patches - int(model.masking_ratio * patches)
    generator = torch.Generator().manual_seed(args.seed + 1000)
    return torch.stack([torch.randperm(patches, generator=generator)[-visible:]
                        for _ in range(args.batch_size * args.gradient_accumulation)]).to(device)


def count_aux(model, images, visible_indices, maximum, *, deterministic=False):
    context = model.encode_visible(images, visible_indices=visible_indices)
    rates, _ = model.predict_intensity_from_context(context)
    if model.fixed_gaussians is not None:
        mode = "deterministic" if deterministic else "sample"
        counts, totals, log_probability, expected = model.sample_counts(rates, mode)
        placement = model.make_base_placement(counts, totals, mode)
        decoded = model.decode_and_render(context, placement)
        return dict(reconstruction_loss_per_image=(decoded.reconstructions - images).square().mean((1, 2, 3)),
            count_log_prob=log_probability, expected_count=expected,
            raw_expected_count=rates.sum(-1), counts=totals)
    sampling_rates = rates
    if getattr(model, "allocation_mode", "learned") == "uniform":
        sampling_rates = rates.float().mean(dim=-1, keepdim=True).expand_as(rates)
    totals = torch.full((len(images),), maximum, device=images.device, dtype=torch.long)
    if deterministic:
        counts = largest_remainder_counts(sampling_rates.detach(), totals)
        mode = "deterministic"
    else:
        # Force the support's largest total, retaining an actual multinomial
        # cell allocation and the exact bounded joint log probability.
        choices = torch.multinomial(sampling_rates.detach(), maximum, replacement=True)
        counts = torch.zeros_like(rates, dtype=torch.long).scatter_add_(
            1, choices, torch.ones_like(choices, dtype=torch.long))
        mode = "sample"
    _, _, expected = bounded_poisson_statistics(sampling_rates, maximum)
    log_probability = bounded_poisson_log_prob(sampling_rates, counts, maximum)
    placement = model.make_base_placement(counts, totals, mode)
    decoded = model.decode_and_render(context, placement)
    reconstruction_loss = (decoded.reconstructions - images).square().mean((1, 2, 3))
    return dict(reconstruction_loss_per_image=reconstruction_loss,
        count_log_prob=log_probability, expected_count=expected,
        raw_expected_count=rates.sum(-1), counts=totals)


def finite_gradients(model, required_prefixes):
    gradient_tensors = [(name, parameter.grad) for name, parameter in model.named_parameters()
                        if parameter.grad is not None]
    if not gradient_tensors:
        raise RuntimeError("The profile did not produce any gradients")
    for name, gradient in gradient_tensors:
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f"Nonfinite profile gradient: {name}")
    for prefix in required_prefixes:
        if not any(name.startswith(prefix) for name, _ in gradient_tensors):
            raise RuntimeError(f"No backward path for {prefix}")
    return {prefix: parameter_gradient_norm(model, prefix) for prefix in required_prefixes}


def required_spatial_gradients(args):
    """Return modules that must participate in this profile's objective."""
    required = ["encoder.", "dynamic_query.", "to_gaussians."]
    if args.fixed_gaussians is None or args.allocation_mode != "uniform":
        required.insert(1, "intensity_reader.")
    if args.stage == "dual_ca":
        required.append("query_reader.")
    return required


def spatial_profile(model, batches, visible_indices, args, device):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4,
                                 betas=(.9, .95), weight_decay=.05)
    objective_args = argparse.Namespace(count_cost=args.count_cost, reference_budget=512.)
    # With a fixed total and uniform cell probabilities, the allocation law is
    # parameter-free. The intensity reader still runs to produce diagnostics,
    # but it is intentionally absent from the reconstruction objective's
    # backward graph. Dynamic-total uniform runs retain a learnable total-count
    # term, as do fixed-total learned-allocation runs.
    required = required_spatial_gradients(args)
    steps = []
    for step in range(args.steps):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        objectives, losses = [], []
        for images, indices in zip(batches["training"].split(args.batch_size),
                                   visible_indices.split(args.batch_size)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                aux = count_aux(model, images, indices, args.max_gaussians)
                objective, _ = count_objective(aux, objective_args, dict(value=.2, updates=1))
                scaled_objective = objective / args.gradient_accumulation
            if not torch.isfinite(scaled_objective):
                raise FloatingPointError("Nonfinite capacity-profile count objective")
            scaled_objective.backward()
            objectives.append(float(objective.detach()))
            losses.append(float(aux["reconstruction_loss_per_image"].mean().detach()))
            # Each backward graph is freed before the next microbatch.
            del aux, objective, scaled_objective
        gradient_norms = finite_gradients(model, required)
        optimizer.step()
        torch.cuda.synchronize(device)
        steps.append(dict(step=step + 1, objective=sum(objectives) / len(objectives),
            mse=sum(losses) / len(losses), microbatches=len(objectives),
            gradient_norms=gradient_norms, seconds=time.perf_counter() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    started = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        aux = count_aux(model, batches["validation"], visible_indices[:len(batches["validation"])],
                        args.max_gaussians, deterministic=True)
    if not torch.isfinite(aux["reconstruction_loss_per_image"]).all():
        raise FloatingPointError("Nonfinite capacity-profile validation reconstruction")
    torch.cuda.synchronize(device)
    return dict(precision="bf16", forced_total=getattr(args, "fixed_gaussians", None) or args.max_gaussians,
        microbatch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
        effective_batch_size=args.batch_size * args.gradient_accumulation,
        allocation=("fixed-total multinomial; p(cell)=1/64" if getattr(args, "fixed_gaussians", None)
            and args.allocation_mode == "uniform" else
            "fixed-total multinomial; allocation-only log_prob" if getattr(args, "fixed_gaussians", None)
            else "bounded total with uniform p(cell)=1/64" if args.allocation_mode == "uniform" else
            "sampled multinomial conditional on forced worst-case total; exact bounded log_prob"),
        optimizer="AdamW", optimizer_betas=[.9, .95], steps=steps,
        optimizer_state_entries=len(optimizer.state),
        validation=dict(mse=float(aux["reconstruction_loss_per_image"].mean()),
                        seconds=time.perf_counter() - started, finite=True),
        optimization_updates_discarded=True)


@torch.no_grad()
def gain_state(teacher, predictor, images, visible_indices, args):
    context = teacher.encode_visible(images, visible_indices=visible_indices)
    rates, cell_features = teacher.predict_intensity_from_context(context)
    base_total = args.max_gaussians - args.gain_block_size * args.gain_max_rounds
    totals = torch.full((len(images),), base_total, device=images.device, dtype=torch.long)
    counts = largest_remainder_counts(rates.detach(), totals)
    placement = teacher.make_base_placement(counts, totals, "deterministic")
    reconstruction = teacher.decode_and_render(context, placement).reconstructions
    prefix_depth = args.gain_max_rounds - 1
    for _ in range(prefix_depth):
        # Include the predictor invocation used by the training prefix policy.
        selected = predictor(context, reconstruction, placement, cell_features).argmax(-1)
        placement = append_cell_block(placement, selected, args.gain_block_size,
                                      intensity_grid=teacher.intensity_grid)
        reconstruction = teacher.decode_and_render(context, placement).reconstructions
    cells = math.prod(teacher.intensity_grid)
    candidate_count = min(args.gain_candidates, cells)
    selected = torch.stack([torch.randperm(cells, device=images.device)[:candidate_count]
                            for _ in range(len(images))])
    labels, valid = supervise_candidates(context, teacher, placement, reconstruction,
        images, selected, args.gain_block_size, intensity_grid=teacher.intensity_grid)
    if not valid.all() or not torch.isfinite(labels).all():
        raise RuntimeError("Gain capacity state did not execute all requested candidates")
    return context, placement, reconstruction, cell_features, selected, labels, valid


def gain_profile(teacher, batches, visible_indices, args, device):
    teacher.eval().requires_grad_(False)
    frozen_hash = teacher_fingerprint(teacher)
    predictor = ReconstructionGainPredictor(dim=teacher.decoder_dim,
        intensity_grid=teacher.intensity_grid, max_gaussians=args.max_gaussians,
        fourier_bands=teacher.fourier_bands, heads=8).to(device).train()
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=1e-4,
                                 betas=(.9, .95), weight_decay=.05)
    steps = []
    for step in range(args.steps):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        state = gain_state(teacher, predictor, batches["training"], visible_indices, args)
        context, placement, reconstruction, features, selected, labels, valid = state
        if step == 0:
            # This local scale only stabilizes a discarded capacity-profile loss;
            # it is not the real training pilot or a saved experimental setting.
            predictor.gain_scale.fill_(labels[valid].square().mean().sqrt().clamp_min(1e-6))
        outputs = predictor(context, reconstruction, placement, features)
        loss = (outputs.gather(1, selected) - labels / predictor.gain_scale).square()[valid].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite gain capacity-profile loss")
        loss.backward()
        gradients = finite_gradients(predictor, ["image_branch.", "state_attention.", "output_head."])
        optimizer.step()
        if any(parameter.grad is not None for parameter in teacher.parameters()):
            raise RuntimeError("Gain capacity profile produced teacher gradients")
        torch.cuda.synchronize(device)
        steps.append(dict(step=step + 1, gain_loss=float(loss.detach()),
            label_min=float(labels.min()), label_max=float(labels.max()),
            gradient_norms=gradients, seconds=time.perf_counter() - started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
        del state, context, placement, reconstruction, features, selected, labels, valid, outputs, loss
    optimizer.zero_grad(set_to_none=True)
    predictor.eval()
    started = time.perf_counter()
    with torch.no_grad():
        state = gain_state(teacher, predictor, batches["validation"], visible_indices, args)
        context, placement, reconstruction, features, selected, labels, valid = state
        outputs = predictor(context, reconstruction, placement, features)
        if not torch.isfinite(outputs).all():
            raise FloatingPointError("Nonfinite gain capacity-profile validation prediction")
    torch.cuda.synchronize(device)
    if teacher_fingerprint(teacher) != frozen_hash:
        raise RuntimeError("Frozen S2 teacher changed during capacity profiling")
    return dict(precision="fp32", teacher_precision="fp32_no_tf32",
        forced_base_total=args.max_gaussians - args.gain_block_size * args.gain_max_rounds,
        prefix_depth=args.gain_max_rounds - 1, current_total=args.max_gaussians - args.gain_block_size,
        candidate_total=args.max_gaussians, candidates_per_state=min(args.gain_candidates, 64),
        gain_block_size=args.gain_block_size, gain_max_rounds=args.gain_max_rounds,
        teacher_frozen_and_bitwise_unchanged=True, teacher_state_sha256=frozen_hash,
        optimizer="AdamW_head_only", optimizer_state_entries=len(optimizer.state),
        scale_for_discarded_profile_only=float(predictor.gain_scale), steps=steps,
        validation=dict(seconds=time.perf_counter() - started, finite=True),
        optimization_updates_discarded=True)


def main():
    args = arguments()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    receipt = dict(status="running", stage=args.profile_name or args.stage, model_stage=args.stage,
        execution_kind="worst_case_capacity_profile",
        started_at=utc_now(), pid=os.getpid(), arguments={name: str(value) if isinstance(value, Path) else value
            for name, value in vars(args).items()},
        checkpoint=str(args.checkpoint.resolve()) if args.checkpoint is not None else None,
        source_checkpoint_used=not args.from_scratch,
        batch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
        effective_batch_size=args.batch_size * args.gradient_accumulation,
        memory_fraction=args.memory_fraction, source_seal_sha256=args.source_seal_sha256,
        command_sha256=args.command_sha256,
        checkpoint_written=False, experiment_results=False)
    started = time.perf_counter()
    device = torch.device(args.device)
    exit_code = 0
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Real CUDA capacity profiling requires an available GPU")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
        if args.stage != "gain" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("S1/S2 capacity profile requires BF16 support")
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("highest" if args.stage == "gain" else "high")
        if args.stage == "gain":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        receipt.update(device=str(device), gpu_name=torch.cuda.get_device_name(device),
            gpu_uuid=device_uuid(device), torch=torch.__version__, torch_cuda=torch.version.cuda,
            free_bytes_before_profile=torch.cuda.mem_get_info(device)[0],
            total_device_bytes=torch.cuda.get_device_properties(device).total_memory,
            source_sha256={name: sha256(ROOT / name) for name in (*SOURCE_FILES,
                "src/gain_controller.py", "src/gain_predictor.py", "training/gain_supervision.py",
                "training/train_gain.py", "scripts/profile_spatial_training.py")})
        if args.gpu_uuid is not None and receipt["gpu_uuid"] != args.gpu_uuid:
            raise ValueError(f"Physical GPU UUID mismatch: expected {args.gpu_uuid}, got {receipt['gpu_uuid']}")
        model, lineage = build_profile_model(args)
        receipt.update(fixed_gaussians=args.fixed_gaussians,
            profiled_total_per_image=args.fixed_gaussians or args.max_gaussians)
        receipt.update(lineage=lineage, model_config=MODEL_CONFIG,
            reader_config=model.reader_config, parameters=sum(p.numel() for p in model.parameters()),
            max_gaussians=args.max_gaussians,
            source_checkpoint_sha256=lineage["source_checkpoint_sha256"])
        model = model.to(device=device, dtype=torch.float32)
        batches, names = real_batches(args, device)
        visible_indices = fixed_visible_indices(model, args, device)
        receipt.update(partition_sha256=sha256(args.partition_file), selected_names=names,
            visible_indices=visible_indices.cpu().tolist(), image_shape=list(batches["training"].shape))
        torch.cuda.reset_peak_memory_stats(device)
        receipt["profile"] = (gain_profile(model, batches, visible_indices, args, device)
            if args.stage == "gain" else spatial_profile(model, batches, visible_indices, args, device))
        if args.checkpoint is not None and sha256(args.checkpoint) != receipt["source_checkpoint_sha256"]:
            raise RuntimeError("Source checkpoint changed during capacity profile")
        receipt.update(status="passed", finite_forward_backward_optimizer=True,
                       source_checkpoint_unchanged=True if args.checkpoint is not None else None)
    except Exception as error:
        exit_code = 1
        receipt.update(status="failed", error_type=type(error).__name__, error=str(error),
            out_of_memory=isinstance(error, torch.cuda.OutOfMemoryError),
            traceback=traceback.format_exc())
    finally:
        receipt.update(finished_at=utc_now(), profiled_at=utc_now(), elapsed_seconds=time.perf_counter() - started)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                receipt.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
                receipt["required_free_bytes"] = math.ceil(max(receipt["peak_allocated_bytes"],
                    receipt["peak_reserved_bytes"]) * 1.2) + 1024 ** 3
            except Exception as error:
                receipt["memory_stats_error"] = str(error)
        atomic_json(args.output, receipt)
        print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
