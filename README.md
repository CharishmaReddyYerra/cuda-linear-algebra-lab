# CUDA Linear Algebra Lab

Benchmark matrix routines on real tabular data and explain the numerical tradeoffs behind Gauss-Jordan elimination.

## Why This Project Exists

Fast matrix code is not only about speed. Numerical stability, conditioning, precision, and memory layout all shape whether an algorithm is trustworthy. This project turns a CUDA/HPC background into a visible numerical-methods artifact.

## Demo

- Static report: `docs/index.html`
- Metrics artifact: `artifacts/report_metrics.json`
- CUDA extension target: `kernels/gauss_jordan_notes.cu`

## Dataset

The report uses the UCI Wine Quality red wine dataset. It builds a feature covariance matrix from real chemical measurements, then benchmarks inversion with Gauss-Jordan elimination.

## Method

- Parse real numeric features from the UCI dataset.
- Build a covariance-like matrix.
- Invert it with partial-pivot Gauss-Jordan elimination.
- Estimate reconstruction error from `A * A^-1`.
- Report runtime scaling for different matrix sizes.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/build_report.py
pytest
```

## Limitations

The current report is CPU-verifiable so it can run anywhere. The CUDA kernel file documents the GPU extension path, but full GPU benchmarks require a CUDA-capable machine.

