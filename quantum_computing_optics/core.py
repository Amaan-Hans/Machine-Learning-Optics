from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
from typing import Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class GridConfig:
    n: int = 2**10
    dx: float = 8e-6


@dataclass(frozen=True)
class FieldConfig:
    sigma: float = 9e-4
    alpha: float = 2 * np.pi
    zernike_n: int = 2
    zernike_m: int = 2


@dataclass(frozen=True)
class GSConfig:
    n_iters: int = 200
    seed: int = 0
    beta: float = 0.8
    use_hio: bool = True
    gamma: float = 0.9


def make_grid(cfg: GridConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.linspace(-cfg.n / 2 * cfg.dx, cfg.n / 2 * cfg.dx, cfg.n)
    y = np.linspace(-cfg.n / 2 * cfg.dx, cfg.n / 2 * cfg.dx, cfg.n)
    xx, yy = np.meshgrid(x, y)
    rho = np.sqrt(xx**2 + yy**2) / ((cfg.n / 2) * cfg.dx)
    mask = rho <= 1
    return xx, yy, mask


def r_nm(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    radial = np.zeros_like(rho)
    m = abs(m)
    if (n - m) % 2 != 0:
        return radial
    for k in range((n - m) // 2 + 1):
        num = (-1) ** k * math.factorial(n - k)
        den = (
            math.factorial(k)
            * math.factorial((n + m) // 2 - k)
            * math.factorial((n - m) // 2 - k)
        )
        radial += (num / den) * rho ** (n - 2 * k)
    return radial


def z_nm(n: int, m: int, rho: np.ndarray, phi: np.ndarray, mask: np.ndarray) -> np.ndarray:
    zernike = np.zeros_like(rho)
    if m > 0:
        zernike[mask] = r_nm(n, m, rho[mask]) * np.cos(m * phi[mask])
    elif m < 0:
        zernike[mask] = r_nm(n, m, rho[mask]) * np.sin(abs(m) * phi[mask])
    else:
        zernike[mask] = r_nm(n, 0, rho[mask])
    return zernike


def generate_field(grid_cfg: GridConfig, field_cfg: FieldConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xx, yy, mask = make_grid(grid_cfg)
    rho = np.sqrt(xx**2 + yy**2) / ((grid_cfg.n / 2) * grid_cfg.dx)
    phi = np.arctan2(yy, xx)

    amplitude = np.exp(-(xx**2 + yy**2) / field_cfg.sigma**2)
    zernike = z_nm(field_cfg.zernike_n, field_cfg.zernike_m, rho, phi, mask)
    phase = field_cfg.alpha * zernike
    u_complex = (amplitude * mask) * np.exp(1j * phase)
    return u_complex, mask, phase


def measurements(u_complex: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    a1 = np.abs(u_complex)
    u2 = np.fft.fft2(u_complex, norm="ortho")
    a2 = np.abs(u2)
    return a1, a2


def save_measurements(output_dir: str | Path, a1: np.ndarray, a2: np.ndarray, phi_true: np.ndarray) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "A1.npy", a1)
    np.save(out / "A2.npy", a2)
    np.save(out / "phi_true.npy", phi_true)


def gerchberg_saxton(a1: np.ndarray, a2: np.ndarray, cfg: GSConfig) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    phi0 = rng.uniform(-np.pi, np.pi, a1.shape)
    u1 = a1 * np.exp(1j * phi0)
    u1_old = u1.copy()
    errors = []

    for _ in range(cfg.n_iters):
        u2_tmp = np.fft.fft2(u1, norm="ortho")
        mag = cfg.beta * a2 + (1 - cfg.beta) * np.abs(u2_tmp)
        u2 = mag * np.exp(1j * np.angle(u2_tmp))
        u1_tmp = np.fft.ifft2(u2, norm="ortho")
        u1_new = a1 * np.exp(1j * np.angle(u1_tmp))

        if cfg.use_hio:
            u1 = u1_new + cfg.gamma * (u1_new - u1_old)
        else:
            u1 = u1_new
        u1_old = u1_new.copy()

        u2_check = np.fft.fft2(u1, norm="ortho")
        errors.append(np.mean((np.abs(u2_check) - a2) ** 2))

    return u1, np.asarray(errors)


def evaluate_fields(u_true: np.ndarray, u_est: np.ndarray, dx: float) -> Dict[str, np.ndarray | float | complex]:
    amp_true = np.abs(u_true)
    amp_est = np.abs(u_est)
    phi_true = np.angle(u_true)
    phi_est = np.angle(u_est)
    phase_err = np.angle(np.exp(1j * (phi_est - phi_true)))
    amp_mse = np.mean((amp_true - amp_est) ** 2)

    inner = np.sum(u_true * np.conj(u_est)) * dx * dx
    norm_true = np.sum(np.abs(u_true) ** 2) * dx * dx
    norm_est = np.sum(np.abs(u_est) ** 2) * dx * dx
    fidelity = np.abs(inner) ** 2 / (norm_true * norm_est)

    return {
        "inner": inner,
        "F": fidelity,
        "amp_mse": amp_mse,
        "phase_err": phase_err,
        "amp_true": amp_true,
        "amp_est": amp_est,
        "phi_true": phi_true,
        "phi_est": phi_est,
    }

