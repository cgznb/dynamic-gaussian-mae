#!/usr/bin/env python3
"""Compatibility name forwarding to the isolated symmetry-breaking trainer."""
if __package__:
    from .train_cam_symbreak_ddp import *  # noqa: F401,F403
else:
    from train_cam_symbreak_ddp import *  # noqa: F401,F403

if __name__ == "__main__":
    raise SystemExit(main())
