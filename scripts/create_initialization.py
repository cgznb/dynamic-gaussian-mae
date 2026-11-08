#!/usr/bin/env python3
"""Save a seeded, untrained baseline for shared baseline/dynamic initialization."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gmae import GMAE
from training.train_baseline import MODEL_CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=44)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = GMAE(**MODEL_CONFIG)
    payload = dict(model=model.state_dict(), step=0, epoch=0,
                   seed=args.seed, model_config=MODEL_CONFIG)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents silently replacing a shared initialization.
    with args.output.open('xb') as handle:
        torch.save(payload, handle)
    print(f'Saved untrained shared initialization: {args.output}')


if __name__ == '__main__':
    main()
