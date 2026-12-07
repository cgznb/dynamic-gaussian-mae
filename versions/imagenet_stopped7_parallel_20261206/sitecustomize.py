"""Suite-local hook for only the three approved future parent torchrun launches."""
import sys

_SUITE = "/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205"
_TRAINER = _SUITE + "/source/linprobe/train_imagenet_linear_probe_ddp.py"
_ORIGINAL_ARGV = getattr(sys, "orig_argv", ())
_PARENT = any(
    value == "-m" and index + 1 < len(_ORIGINAL_ARGV)
    and _ORIGINAL_ARGV[index + 1] == "torch.distributed.run"
    for index, value in enumerate(_ORIGINAL_ARGV)
)
_TAIL_MODELS = ("s1_head", "s3_head", "s3_fixed")
_TAIL_PRESENT = any(
    value in tuple("--model-id=" + model for model in _TAIL_MODELS)
    or (value == "--model-id" and index + 1 < len(sys.argv)
        and sys.argv[index + 1] in _TAIL_MODELS)
    for index, value in enumerate(sys.argv)
)
_SMOKE_OR_CHECK = "--smoke-test" in sys.argv or "--check-only" in sys.argv

if _PARENT and _TRAINER in sys.argv and _TAIL_PRESENT and not _SMOKE_OR_CHECK:
    # Once an exact suite trainer launch is identified, failure must stop Python.
    # Python normally prints and ignores sitecustomize import errors.
    try:
        import importlib.util
        import os
        from pathlib import Path

        _GATE_PATH = Path(_SUITE) / "runtime/parallel_gate.py"
        _SPEC = importlib.util.spec_from_file_location("_gmae_stopped7_parallel_gate", _GATE_PATH)
        if _SPEC is None or _SPEC.loader is None:
            raise RuntimeError("Cannot load the suite parallel gate")
        _GATE_MODULE = importlib.util.module_from_spec(_SPEC)
        sys.modules[_SPEC.name] = _GATE_MODULE
        _SPEC.loader.exec_module(_GATE_MODULE)
        _GATE_MODULE.maybe_acquire(Path(_SUITE))
    except BaseException as _ERROR:
        import os
        sys.stderr.write("GMAE parallel gate refused launch: " + repr(_ERROR) + "\n")
        sys.stderr.flush()
        os._exit(79)
