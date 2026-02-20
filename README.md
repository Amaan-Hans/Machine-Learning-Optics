# Quantum-Computing-Optics (Refactored)

This repository contains optical phase retrieval experiments built around the Gerchberg-Saxton (GS) algorithm.

The codebase has been refactored into reusable modules so contributors can add new propagators, priors, and models without modifying monolithic scripts.

## Project Layout

```text
Machine-Learning-Optics/
  quantum_computing_optics/
    __init__.py
    core.py              # field generation, GS reconstruction, evaluation
    sweep.py             # sweep orchestration + metadata/image output
    results.py           # load/select experiments for viewers
    visualization.py     # plotting helpers
  Gerchberg-saxton.py    # single experiment CLI
  gerchberg-saxton-alg.py# compatibility entry point
  Variable-sweep.py      # sweep CLI
  view_results.py        # Streamlit result explorer
  Simulations/           # generated A1/A2/phi_true (created at runtime)
  Runs/                  # sweep outputs (created at runtime)
```

## Setup

```bash
python -m pip install numpy matplotlib streamlit pillow
```

## Usage

### 1. Run one experiment

```bash
python Gerchberg-saxton.py --iterations 200 --beta 0.8 --zernike-n 2 --zernike-m 2
```

This will:
- generate a synthetic field
- save measurement arrays into `Simulations/`
- run GS reconstruction
- print fidelity + amplitude MSE
- display reconstruction plots

### 2. Run a sweep

```bash
python Variable-sweep.py --iterations 250 --workers 8
```

This writes timestamped outputs in `Runs/run_YYYY-MM-DD_HH-MM-SS/`.

### 3. Browse sweep results

```bash
python -m streamlit run view_results.py
```

## Extension Points

- Add alternative reconstruction algorithms in `quantum_computing_optics/core.py`.
- Add parameterized experiments in `quantum_computing_optics/sweep.py`.
- Add richer dashboards in `view_results.py` using helpers from `quantum_computing_optics/results.py`.

## Notes

- `gerchberg-saxton-alg.py` is preserved as a compatibility alias.
- Existing workflows can continue using top-level scripts while new work targets the package modules.
