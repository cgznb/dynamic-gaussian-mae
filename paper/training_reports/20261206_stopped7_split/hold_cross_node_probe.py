"""Hold a dedicated test lock until the remote helper proves it is blocked."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import time
from datetime import datetime, timezone


def write(path, data):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper-root", type=Path, required=True)
    parser.add_argument("--attempt-id", required=True)
    args = parser.parse_args()
    probe = args.helper_root / "cross_node_probe"
    probe.mkdir(parents=True, exist_ok=True)
    lock_path = args.helper_root / "locks" / "cross_node_probe.lockdir"
    lock_path.mkdir()
    armed = {"attempt_id": args.attempt_id, "armed_at": now(),
             "hostname": socket.gethostname(), "pid": os.getpid(),
             "lock_path": str(lock_path)}
    write(probe / "armed.json", armed)
    print(json.dumps({"event": "probe_armed", **armed}), flush=True)
    try:
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            reply_path = probe / "remote_saw_blocked.json"
            if reply_path.exists():
                reply = json.loads(reply_path.read_text())
                if reply.get("attempt_id") == args.attempt_id:
                    lock_path.rmdir()
                    write(probe / "local_released.json", {
                        "attempt_id": args.attempt_id, "released_at": now(),
                        "reason": "remote helper observed shared mkdir lock contention"})
                    print(json.dumps({"event": "probe_released", "attempt_id": args.attempt_id}), flush=True)
                    return
            time.sleep(0.5)
        raise TimeoutError("Remote helper did not prove lock contention within 900 seconds")
    finally:
        if lock_path.exists():
            lock_path.rmdir()


if __name__ == "__main__":
    main()
