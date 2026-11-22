#!/usr/bin/env python3
"""Real-gsplat CUDA checks for legacy, spatial readers and signed gain labels."""
import argparse
import contextlib
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def configure_cuda(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the real renderer check")
    if args.device == "auto":
        candidates = [(torch.cuda.mem_get_info(index)[0], index)
                      for index in range(torch.cuda.device_count())]
        free_bytes, index = max(candidates, key=lambda candidate: (candidate[0], -candidate[1]))
        device = torch.device("cuda", index)
    else:
        device = torch.device(args.device)
        free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 2 * 1024 ** 3:
        raise RuntimeError("The smoke check needs at least 2 GiB of currently free CUDA memory")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    torch.set_num_threads(1)
    return device, free_bytes


def spatial_check(args, device, free_bytes):
    import gsplat
    import torch
    from src.spatial_gmae import SpatialIntensityGMAE

    reports = []
    stage = "dual_ca" if args.model_stage == "gain" else args.model_stage
    precisions = ("fp32", "bf16") if args.precision == "both" else (args.precision,)
    for precision in precisions:
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support the requested BF16 check")
        torch.manual_seed(44)
        torch.cuda.manual_seed_all(44)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        model = SpatialIntensityGMAE(image_size=(24, 32), patch_size=8,
            encoder_dim=32, encoder_depth=1, encoder_heads=4, encoder_dim_head=8,
            decoder_dim=32, decoder_depth=1, decoder_heads=4, decoder_dim_head=8,
            dropout=0, masking_ratio=.75, intensity_grid=(2, 2),
            initial_expected_count=8, max_gaussians=16, reader_heads=4,
            reader_chunk_size=2, model_stage=stage).to(device).train()
        # Test the reader's policy gradient after the initial all-zero output
        # head condition, without changing production initialization.
        torch.nn.init.normal_(model.intensity_head[-1].weight, std=.02)
        images = torch.rand(2, 3, 24, 32, device=device)
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                    if precision == "bf16" else contextlib.nullcontext())
        with autocast:
            auxiliary = model(images, return_aux=True, return_imgs=True, return_mask=True)
            from repro.train_intensity_celeba_paper200 import count_objective
            objective, _ = count_objective(auxiliary,
                argparse.Namespace(count_cost=.001, reference_budget=512),
                dict(value=.2, updates=1))
        assert torch.isfinite(objective)
        assert torch.isfinite(auxiliary["reconstructions"]).all()
        objective.backward()
        gradients = {}
        prefixes = ["intensity_reader.", "dynamic_query.", "to_gaussians."]
        if stage == "dual_ca":
            prefixes.append("query_reader.")
        for prefix in prefixes:
            selected = [p.grad for name, p in model.named_parameters()
                        if name.startswith(prefix) and p.grad is not None]
            assert selected and all(torch.isfinite(g).all() for g in selected), prefix
            gradients[prefix] = sum(float(g.abs().sum()) for g in selected)
            assert gradients[prefix] > 0, prefix
        torch.cuda.synchronize(device)
        reports.append(dict(precision=precision, objective=float(objective.detach()),
            mse=float(auxiliary["reconstruction_loss_per_image"].mean().detach()),
            counts=auxiliary["counts"].tolist(), gradient_abs_sums=gradients,
            elapsed_seconds=time.perf_counter() - started,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device)))
        del model, auxiliary, objective
    receipt = dict(status="passed_real_cuda_forward_backward", model_stage=args.model_stage,
        created_utc=datetime.now(timezone.utc).isoformat(), executable=sys.executable,
        torch=torch.__version__, torch_cuda=torch.version.cuda,
        gsplat=getattr(gsplat, "__version__", "unknown"), gsplat_path=gsplat.__file__,
        gpu=torch.cuda.get_device_name(device), device=str(device),
        gpu_uuid=str(getattr(torch.cuda.get_device_properties(device), "uuid", "unavailable")),
        requested_device=args.device, free_bytes_before_smoke=free_bytes,
        memory_fraction=args.memory_fraction, checks=reports,
        note="Tiny spatial models and real gsplat autograd only; no training-quality claim.")
    if args.model_stage == "gain":
        receipt["gain_checks"] = gain_cuda_check(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def gain_cuda_check(device):
    import torch
    from src.spatial_gmae import SpatialIntensityGMAE
    from src.gain_predictor import ReconstructionGainPredictor
    from src.gain_controller import GainConfig, build_base_state, predict_with_gain
    from training.gain_supervision import supervise_candidates

    started = time.perf_counter()
    teacher = SpatialIntensityGMAE(image_size=(24, 32), patch_size=8,
        encoder_dim=32, encoder_depth=1, encoder_heads=4, encoder_dim_head=8,
        decoder_dim=32, decoder_depth=1, decoder_heads=4, decoder_dim_head=8,
        dropout=0, masking_ratio=.75, intensity_grid=(2, 2),
        initial_expected_count=8, max_gaussians=32, reader_heads=4,
        reader_chunk_size=2, model_stage="dual_ca").to(device).eval().requires_grad_(False)
    images = torch.rand(2, 3, 24, 32, device=device)
    with torch.no_grad():
        context = teacher.encode_visible(images)
        placement, reconstruction, _, cell_features, _ = build_base_state(context, teacher)
    frozen = {name: value.clone() for name, value in teacher.state_dict().items()}
    predictor = ReconstructionGainPredictor(dim=32, heads=4, intensity_grid=(2, 2),
        max_gaussians=32, gain_scale=.01).to(device).train()
    candidates = torch.tensor([[0, 3], [1, 2]], device=device)
    labels, valid = supervise_candidates(context, teacher, placement, reconstruction,
                                         images, candidates, 8)
    assert valid.all() and torch.isfinite(labels).all() and not labels.requires_grad
    predicted = predictor(context, reconstruction, placement, cell_features)
    loss = ((predicted.gather(1, candidates) - labels / predictor.gain_scale).square())[valid].mean()
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in predictor.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    gradient_sum = sum(float(gradient.abs().sum()) for gradient in gradients)
    assert gradient_sum > 0
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in teacher.parameters())
    assert all(torch.equal(value, teacher.state_dict()[name]) for name, value in frozen.items())
    predictor.eval()
    controlled = predict_with_gain(context, teacher, predictor, GainConfig(max_rounds=2))
    assert torch.isfinite(controlled.reconstructions).all()
    assert torch.equal(controlled.final_count, controlled.base_count + controlled.added_count)
    torch.cuda.synchronize(device)
    return dict(teacher_precision="fp32", candidates_per_image=2,
        candidate_labels=labels.tolist(), gain_loss=float(loss.detach()),
        head_gradient_abs_sum=gradient_sum, teacher_frozen_and_unchanged=True,
        base_counts=controlled.base_count.tolist(), final_counts=controlled.final_count.tolist(),
        rounds_used=controlled.rounds_used.tolist(), stop_reason=controlled.stop_reason,
        elapsed_seconds=time.perf_counter() - started,
        peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-stage", choices=("legacy", "intensity_ca", "dual_ca", "gain"), default="legacy")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--precision", choices=("fp32", "bf16", "both"), default="both",
                        help="Spatial model precisions; gain teacher/labels always use FP32")
    parser.add_argument("--device", default="auto",
                        help="auto selects the visible GPU with most free memory, or use cuda:N")
    parser.add_argument("--memory-fraction", type=float, default=.02)
    args = parser.parse_args()
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    if args.device != "auto" and not args.device.startswith("cuda"):
        parser.error("--device must be auto or select CUDA")
    if args.output is None:
        names = dict(legacy="environment_verification.json", intensity_ca="s1_cuda_verification.json",
                     dual_ca="s2_cuda_verification.json", gain="gain_cuda_verification.json")
        name = names[args.model_stage]
        args.output = ROOT / ".cache" / name
    device, free_bytes = configure_cuda(args)
    if args.model_stage == "legacy":
        # Preserve the established two-Gaussian renderer verification and its
        # receipt. The pre-existing repro entry remains directly callable too.
        from repro.verify_env import main as legacy_main
        sys.argv = [sys.argv[0], "--output", str(args.output)]
        legacy_main()
    else:
        spatial_check(args, device, free_bytes)


if __name__ == "__main__":
    main()
