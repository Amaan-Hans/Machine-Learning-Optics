from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np


def plot_reconstruction_results(results: Dict[str, np.ndarray], u_true: np.ndarray) -> None:
    amp_true = results["amp_true"]
    amp_est = results["amp_est"]
    phi_true = results["phi_true"]
    phi_est = results["phi_est"]
    phase_err = results["phase_err"]

    u2_true = np.fft.fftshift(np.fft.fft2(u_true, norm="ortho"))
    a2_true = np.abs(u2_true)

    plt.figure(figsize=(14, 8))
    plt.subplot(2, 3, 1)
    plt.imshow(amp_true, cmap="gray")
    plt.title("True amplitude |U|")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(phi_true, cmap="twilight")
    plt.title("True phase arg(U)")
    plt.axis("off")
    plt.colorbar()

    plt.subplot(2, 3, 3)
    plt.imshow(a2_true, cmap="gray")
    plt.title("Far-field amplitude |FFT(U)|")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(amp_est, cmap="gray")
    plt.title("Recovered amplitude |U_est|")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(phi_est, cmap="twilight")
    plt.title("Recovered phase arg(U_est)")
    plt.axis("off")
    plt.colorbar()

    plt.subplot(2, 3, 6)
    plt.imshow(phase_err, cmap="coolwarm")
    plt.title("Wrapped phase error")
    plt.axis("off")
    plt.colorbar()

    plt.tight_layout()
    plt.show()


def save_composite(path: str | Path, amp: np.ndarray, phase: np.ndarray, inten: np.ndarray, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(amp, cmap="gray")
    axes[0].set_title("Amplitude")
    axes[0].axis("off")

    axes[1].imshow(phase, cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[1].set_title("Phase")
    axes[1].axis("off")

    axes[2].imshow(inten, cmap="gray")
    axes[2].set_title("Intensity")
    axes[2].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

