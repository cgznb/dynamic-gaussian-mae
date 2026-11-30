"""Read-only epoch-200 parents. Rebase optimizer LR in memory, never in place."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math

PKG = Path(__file__).resolve().parents[1]
BASE = Path("/projects/xts0030/public/cxx/gaussian_mae")
PARENT = BASE / "runs/gmae_camera_variants_mse_only_20261122"
OUT = BASE / "continuations/camera_mse_halflr_20261124"
PINS = {
    "fixed": "f8157e5279723e66fe25f797cbf31c3c88ca53fecd8944a21d0074e8cf1d9846",
    "camera_head": "7125ab34b1e83ac58bd1ea340db18523d77cad4f156c65af782bbb7851fbf340",
    "camera_token": "1809c2de0fcf852fc7ef1048b0bf27c8bcc35ed733190711a4b87c0e2f2bed71",
}
SRC = {
    "src/gmae.py": "b1e71a3d6cf8236e44aa26c6c7436fe8937c072cbf3792aa53a690960d67b31b",
    "src/gmae_camera.py": "edb045964d6de77e72ede059ccd37c48aa3139c790fa20bb8fe9fc447fed574a",
    "repro/train_celeba_camera_variants.py": "8ba65a8cc92781bd27fffc55162c6493ed968ef1a0a5158e2d11f84089d53c20",
}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def parent(v):
    return PARENT / (v + "_epochval_seed44_b32_v1") / "last.pt"

def require(ok, what):
    if not ok:
        raise ValueError("Continuation preflight failed: " + what)

def rebase(cp, child, path, outdir):
    v = child["variant"]
    require(path.resolve() == parent(v) and outdir.resolve() == OUT / v, "lineage path")
    receipt = json.loads(path.with_name("completion.json").read_text())
    require(receipt["status"] == "completed" and receipt["variant"] == v and
            receipt["checkpoint_sha256"] == PINS[v] == digest(path), "parent identity")
    require(cp["config"]["source_sha256"] == SRC and cp["config"]["variant"] == v, "parent source")
    require(all(digest(PKG/k) == h for k,h in SRC.items() if k.startswith("src/")), "model source")
    require((cp["epoch"], cp["step"], cp["next_batch"], cp["validation_count"]) ==
            (200, 1017400, 0, 200), "parent boundary")
    require(receipt["final_learning_rate"] == 5e-5 and cp["scheduler"]["last_epoch"] == 200
            and all(g["lr"] == 5e-5 for g in cp["optimizer"]["param_groups"]), "parent learning rate")
    require(cp["optimizer"]["state"] and cp["rng"] and cp["last_validation"]["epoch"] == 200, "parent state")
    require(child["lr"] == 2.5e-5 and child["lr_drop_epoch"] == 301 and child["epochs"] == 300,
            "child schedule")
    for group in cp["optimizer"]["param_groups"]:
        group["initial_lr"] = group["lr"] = child["lr"]
    rates = [child["lr"]] * len(cp["optimizer"]["param_groups"])
    cp["scheduler"].update(milestones=Counter([301]), base_lrs=rates, _last_lr=rates)
    cp.update(patience_counter=0, best_val=math.inf)
    for key in ("lr", "lr_drop_epoch", "early_stopping_patience", "source_sha256"):
        cp["config"][key] = child[key]
