from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .core import FieldConfig, GSConfig, GridConfig, generate_field, gerchberg_saxton, measurements
from .visualization import save_composite


@dataclass(frozen=True)
class SweepParams:
    alpha: float
    sigma: float
    beta: float
    zernike_n: int
    zernike_m: int


def make_run_dir(base: str = "Runs") -> Path:
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(base) / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _run_single(args: tuple[str, SweepParams, GridConfig, int]) -> None:
    root, params, grid_cfg, n_iters = args
    folder = (
        Path(root)
        / f"alpha{params.alpha:.2f}_sigma{params.sigma:.1e}_beta{params.beta:.2f}"
        f"_n{params.zernike_n}_m{params.zernike_m}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    field_cfg = FieldConfig(
        sigma=params.sigma,
        alpha=params.alpha,
        zernike_n=params.zernike_n,
        zernike_m=params.zernike_m,
    )
    u_true, _, phase_true = generate_field(grid_cfg, field_cfg)
    a1, a2 = measurements(u_true)
    u_est, _ = gerchberg_saxton(a1, a2, GSConfig(n_iters=n_iters, beta=params.beta))

    amp_est = np.abs(u_est)
    phase_est = np.angle(u_est)

    save_composite(folder / "true_field.png", a1, phase_true, a1**2, "True Field")
    save_composite(folder / "recovered_field.png", amp_est, phase_est, amp_est**2, "Recovered Field")

    plt.figure(figsize=(5, 5))
    plt.imshow(phase_true, cmap="coolwarm")
    plt.title("Zernike Phase")
    plt.axis("off")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(folder / "zernike_phase.png", dpi=150)
    plt.close()

    metadata = {
        "alpha": float(params.alpha),
        "sigma": float(params.sigma),
        "beta": float(params.beta),
        "n": params.zernike_n,
        "m": params.zernike_m,
        "N": grid_cfg.n,
        "dx": grid_cfg.dx,
        "iterations": n_iters,
        "timestamp": datetime.now().isoformat(),
        "cpu_only": True,
    }
    with (folder / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def default_grid() -> GridConfig:
    return GridConfig(n=1024, dx=8e-6)


def default_sweep() -> Sequence[SweepParams]:
    alphas = np.linspace(1 * np.pi, 5 * np.pi, 5)
    sigmas = np.linspace(2e-4, 8e-4, 5)
    betas = np.linspace(0.5, 0.9, 4)
    modes = [(2, 2), (3, 1), (3, 3)]

    params = []
    for n, m in modes:
        for alpha in alphas:
            for sigma in sigmas:
                for beta in betas:
                    params.append(SweepParams(alpha=float(alpha), sigma=float(sigma), beta=float(beta), zernike_n=n, zernike_m=m))
    return params


def run_sweep(
    root: str | os.PathLike[str] | None = None,
    params: Iterable[SweepParams] | None = None,
    grid_cfg: GridConfig | None = None,
    n_iters: int = 250,
    workers: int | None = None,
) -> Path:
    run_root = Path(root) if root else make_run_dir()
    run_root.mkdir(parents=True, exist_ok=True)

    sweep_params = list(params) if params is not None else list(default_sweep())
    grid = grid_cfg or default_grid()
    worker_count = workers if workers is not None else cpu_count()
    jobs = [(str(run_root), p, grid, n_iters) for p in sweep_params]

    with Pool(worker_count) as pool:
        pool.map(_run_single, jobs)
    return run_root

