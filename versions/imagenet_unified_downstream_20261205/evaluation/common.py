"""Strict, restartable output contracts. No training source is modified."""
from __future__ import annotations
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

PROTOCOL_VERSION = "unified-stopped-best-20261205-v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_model_entry(manifest, model_id):
    payload = json.loads(Path(manifest).read_text())
    entries = payload if isinstance(payload, list) else payload.get("models", payload.get("entries", []))
    if isinstance(entries, dict):
        entries = [{"id": key, **value} for key, value in entries.items()]
    matches = [entry for entry in entries if entry["id"] == model_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one manifest model {model_id!r}, found {len(matches)}")
    entry = matches[0]
    required = ("id", "family", "variant", "checkpoint", "source_root", "checkpoint_sha256", "run_dir", "checkpoint_epoch", "source_sha256")
    for name in required:
        if name not in entry:
            raise ValueError(f"Manifest entry missing {name}")
    if entry["family"] not in {"count", "symbreak"}:
        raise ValueError(f"Unsupported authorized family {entry['family']}")
    if Path(entry["id"]).name != entry["id"] or entry["id"] in {".", ".."}:
        raise ValueError("Model id must be a safe single directory component")
    return entry


def verify_inputs(entry):
    checkpoint = Path(entry["checkpoint"])
    if sha256_file(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch: {checkpoint}")
    hashes = entry["source_sha256"]
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("source_sha256 must be a nonempty relative-path-to-SHA256 mapping")
    root = Path(entry["source_root"]).resolve()
    for rel, expected in hashes.items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid sealed source path {rel}")
        if sha256_file(path) != expected:
            raise ValueError(f"Source SHA mismatch: {path}")
    required_source = "src/imagenet_count_only_camera_gmae.py" if entry["family"] == "count" else "src/paper_exact_gmae.py"
    for rel in (required_source, "training/imagenet_data.py"):
        if rel not in hashes:
            raise ValueError(f"Source seal must cover {rel}")
    if entry["family"] == "count" and "src/spatial_reader.py" not in hashes:
        raise ValueError("Count source seal must cover src/spatial_reader.py")


def evaluation_source_hashes():
    root = Path(__file__).parent
    return {path.name: sha256_file(path) for path in sorted(root.glob("*.py"))}


class Stage:
    def __init__(self, root, name, identity, protocol):
        self.root = Path(root) / name
        self.root.mkdir(parents=True, exist_ok=True)
        self.contract = {"version": PROTOCOL_VERSION, "model": identity, "stage": name, "protocol": protocol}
        self.digest = fingerprint(self.contract)
        self.completion = self.root / "completion.json"
        contract_path = self.root / "contract.json"
        if contract_path.exists():
            old = json.loads(contract_path.read_text())
            if fingerprint(old) != self.digest:
                raise ValueError(f"Existing stage contract differs; use an isolated output root: {self.root}")
        else:
            write_json(contract_path, self.contract)

    def done(self):
        if not self.completion.is_file():
            return False
        data = json.loads(self.completion.read_text())
        if data.get("contract_sha256") != self.digest or data.get("status") != "completed":
            raise ValueError(f"Mismatched completion: {self.completion}")
        return verify_stage_completion(self.root)

    def finish(self, summary, artifacts=()):
        write_json(self.root / "summary.json", summary)
        rows = []
        for rel in dict.fromkeys(["summary.json", *[str(p) for p in artifacts]]):
            path = self.root / rel
            if not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError(f"Artifact outside stage: {rel}")
            rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        write_json(self.completion, {"status": "completed", "completed_at": utc_now(), "contract_sha256": self.digest, "artifacts": rows})
        return summary

    def summary(self):
        return json.loads((self.root / "summary.json").read_text())


def verify_stage_completion(stage_root, model_entry=None):
    """Public collector API: validate contract and all declared artifact hashes."""
    root = Path(stage_root)
    if not (root / 'completion.json').is_file():
        return False
    contract = json.loads((root / 'contract.json').read_text())
    completion = json.loads((root / 'completion.json').read_text())
    if contract.get('version') != PROTOCOL_VERSION or contract.get('stage') != root.name:
        raise ValueError(f'Invalid completion version or stage name: {root}')
    artifacts = completion.get('artifacts')
    if not isinstance(artifacts, list) or not artifacts or not any(row.get('path') == 'summary.json' for row in artifacts):
        raise ValueError(f'Completed stage requires declared summary.json and nonempty artifacts: {root}')
    if completion.get('status') != 'completed' or completion.get('contract_sha256') != fingerprint(contract):
        raise ValueError(f'Invalid completion contract: {root}')
    if model_entry is not None and contract['model']['entry'] != model_entry:
        raise ValueError(f'Completion does not belong to requested manifest entry: {root}')
    for artifact in completion['artifacts']:
        path = root / artifact['path']
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('Artifact escapes stage directory')
        if not path.is_file() or path.stat().st_size != artifact['bytes'] or sha256_file(path) != artifact['sha256']:
            raise ValueError(f'Invalid completed artifact: {path}')
    return True
