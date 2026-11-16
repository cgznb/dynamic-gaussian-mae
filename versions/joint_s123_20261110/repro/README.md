# CelebA reconstruction training

The two-epoch baseline completed at cumulative step 10174. To continue it
to the upstream repository's default **50 total epochs** (48 additional
epochs), use `bash repro/continue_celeba_50ep.sh`. This restores model,
optimizer and RNG state, with the same batch 32 / BF16 / seed 44 / full-image
MSE / fixed 256 validation images. It does not change the recipe to the
paper's 400-epoch ImageNet experiment.

Continuation outputs are stored in
`/projects/xts0030/public/cxx/gaussian_mae/runs/celeba_50ep_seed44_b32_v1/`,
also linked from `runs/celeba_50ep_seed44_b32_v1/`. The original two-epoch
run is preserved. `lineage.json` records the parent's checkpoint hashes;
the copied `best.pt` retains the previous best until a new improvement.
The new run's config is `resume_config.json`; its logs start at the
continuation point. A later invocation restores the continuation's own
`last.pt`; the project lock prevents duplicate launches.

Prepared data: `/projects/xts0030/public/cxx/gaussian_mae/celeba/`.
`download_receipt.json` verifies all 202599 original aligned JPEGs, ZIP
CRCs, original filenames and official archive/partition checksums. Download
again with `.venv/bin/python repro/download_celeba.py --workers 32`.

The tested launch command is `bash repro/launch_celeba.sh` from this checkout.
It selects GPU 1, batch 32, BF16, seed 44, two full training epochs and
256 fixed validation images, with an allocator cap of 20% of device memory.
It checks the complete data receipt and holds a project training lock.
Output defaults to `runs/celeba_2ep_seed44_b32_v1/`.

Actual CUDA preflight results are recorded in `runs/preflight/gpu_checks.json`:
batch 64 peaked at about 14.4 GiB in the short probe, but the full-data run
hit the allocator cap on its second training batch after the larger validation.
That failed attempt is preserved at `runs/celeba_2ep_seed44_v1/`; the selected
batch is reduced to 32 for the new run. The checkpoint
restores the data position, optimizer and RNG states. Identical-seed CUDA
runs also show numerical variation without save/load, so exact bitwise
equivalence is not promised. CPU tests with a mock renderer/model are exact.

This is a local training entry point for the third-party
`darshanmakwana412/gaussian-mae` implementation at upstream commit
`3c0648030d6d4f3c34d8f161d423dd211d07b222`. It retains the upstream
384-dimensional, six-layer encoder/decoder, 512 Gaussians, 75% masking,
208×176 center crop, and **full-image RGB MSE**. The trainer averages MSE
across the batch; the original model's default summed loss is available to
existing callers. It is a CelebA reconstruction baseline and does not
reproduce the paper's ImageNet pretraining or downstream metrics.

`src/gmae.py` fixes height/width ordering, returns CHW images in the usual
order, isolates float32 gsplat rendering from transformer AMP, fixes
visible-token rounding and optional Gaussian-position addition, and adds
optional mask output. Rendering explicitly uses `packed=False` because
gsplat 1.5.3's packed path rejects the single-camera white background
shape; the dense path preserves the rendering objective. These corrections are recorded in each run's
`source_model.patch` and source hashes. The standalone runner needs
PyTorch, NumPy, Pillow, einops, OmegaConf and a compatible CUDA gsplat;
it uses no Lightning or W&B service. Python 3.10, Torch 2.1.x/cu121 and
the gsplat 1.5.3 pt21cu121 wheel are compatible with this entry point.
Actual CUDA forward/backward verification is required before a formal run.

Provide the aligned CelebA image directory and official
`list_eval_partition.txt`. The partition must contain 162770 training,
19867 validation and 19962 test filenames. No test images are loaded.
Validation uses the first 256 sorted official validation filenames by
default, so its reported MSE is a **fixed validation subset** result.

```bash
cd /personal_fast_storage/GMAE
CUDA_VISIBLE_DEVICES=1 .venv/bin/python repro/train_celeba.py \
  --image-dir /path/to/img_align_celeba \
  --partition-file /path/to/list_eval_partition.txt \
  --outdir /path/to/runs/celeba_seed44 \
  --epochs 2 --batch-size 4 --precision bf16 --workers 4 \
  --device cuda:0 --memory-fraction 0.2 --threads 4
```

Check the selected GPU's free memory and run a separate bounded probe
first, using a separate output directory and adding
`--max-steps 3 --train-limit 32 --val-samples 8 --val-every 100`.
Remove `--max-steps` and `--train-limit` for the full two-epoch run.

To resume, use the same configuration and output directory, adding
`--resume /path/to/runs/celeba_seed44/last.pt`. Epoch permutations,
next-batch position, optimizer, AMP scaler, and Python/NumPy/Torch RNG
states are restored. Input transforms are deterministic. CUDA rasterizer
bitwise determinism is not guaranteed. Source hashes, batch size, seed,
precision and optimizer settings must match the checkpoint.

Each run records its config, upstream commit, source hashes/patch,
official partition hash and exact selected filenames. `events.jsonl`,
`metrics.csv` and `progress.json` provide local progress. Every 200 steps
and each epoch, validation creates an image with three columns: original,
masked input (gray), and reconstruction. `best.pt` and `last.pt` are atomic
checkpoints; the latest state is saved every 1000 steps and each epoch.
`completion.json` distinguishes bounded probes from full selected-data
training and includes the checkpoint hash. Failures write `failure.json`.
The output directory is protected by a process lock. GPU memory fraction
limits this process's PyTorch allocator; it is not a reservation or a
limit on all CUDA allocations made by external extensions.
