# Runtime gate for the second four-GPU job

This adds a scheduling lock to future parent `python -m torch.distributed.run`
processes for `s1_head`, `s3_head`, and `s3_fixed`. It does not modify the sealed
trainer or an already-running Python process. Other models, worker ranks,
smokes and check-only launches bypass the hook.

Deploy `gate.py` as `SUITE/runtime/parallel_gate.py`, then deploy
`sitecustomize.py` as `SUITE/runtime/python_deps/sitecustomize.py`. The latter
directory is already first on the original job's `PYTHONPATH`. Stage both and
the plan before activating the hook last, using atomic renames.

The plan path is `SUITE/parallel_split_20261206/gate_plan.json`. Its fields are:

```json
{
  "schema_version": 1,
  "enabled": true,
  "suite_root": "SUITE absolute path",
  "manifest": "SUITE/inputs/manifest.json",
  "output_root": "SUITE/results",
  "trainer": "SUITE/source/linprobe/train_imagenet_linear_probe_ddp.py",
  "models": ["s1_head", "s3_head", "s3_fixed"],
  "sha256": {
    "inputs/manifest.json": "SHA256",
    "source/linprobe/train_imagenet_linear_probe_ddp.py": "SHA256",
    "runtime/parallel_gate.py": "SHA256",
    "runtime/python_deps/sitecustomize.py": "SHA256"
  }
}
```

`validate_plan(Path(SUITE))` performs CPU-only checks of this exact schema,
paths, model allowlist, and all four file hashes. The helper should call it in
preflight and then use the original trainer arguments. Do not acquire the
model lock in the helper controller: the new parent torchrun acquires it.

The strict formal command is the original runner's command: standalone,
four ranks, exact manifest and shared results root, model ID, batch512,
feature accumulation2, epochs90, and auto-resume. Additional flags are refused.
The role label can be set with `GMAE_SPLIT_ROLE=helper`; absence means original.

Lock files and per-attempt event records are under the parallel split scope,
not the scientific result directory. A second parent waits before importing
Torch or creating a distributed process group. After the lock is released,
the unchanged trainer verifies an existing completion and skips it, or
resumes an incomplete checkpoint. Each lease survives until parent process
exit and its descriptor is close-on-exec. Normal torchrun termination closes
workers before releasing the lease; a killed container releases the lock as
its processes exit. Never manually delete lock files while either job runs.

Python normally ignores sitecustomize errors, so a selected formal launch
fails closed with exit79 on missing code, invalid plan, protocol mismatch,
identity mismatch, or locking errors.

Run `python test_gate.py` for CPU-only fake-module subprocess tests. Tests use
temporary directories and never touch the real suite, CUDA, or platform.
