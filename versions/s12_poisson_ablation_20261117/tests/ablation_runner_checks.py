#!/usr/bin/env python3
"""Exact resume, optimizer/RNG, accumulation and validation in both fixed arms."""
from transport_runner_checks import main

if __name__ == '__main__':
    main('transport_score', 4)
    main('density_score', 4)
