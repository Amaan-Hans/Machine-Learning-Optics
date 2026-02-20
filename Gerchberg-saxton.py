import argparse
from pathlib import Path

import numpy as np

from quantum_computing_optics.core import (
    FieldConfig,
    GSConfig,
    GridConfig,
    evaluate_fields,
    generate_field,
    gerchberg_saxton,
    measurements,
    save_measurements,
)
from quantum_computing_optics.visualization import plot_reconstruction_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Gerchberg-Saxton reconstruction experiment.")
    parser.add_argument("--n", type=int, default=2**10, help="Grid resolution.")
    parser.add_argument("--dx", type=float, default=8e-6, help="Pixel size in meters.")
    parser.add_argument("--sigma", type=float, default=9e-4, help="Gaussian beam width.")
    parser.add_argument("--alpha", type=float, default=2 * np.pi, help="Zernike phase scale.")
    parser.add_argument("--zernike-n", type=int, default=2, help="Zernike n index.")
    parser.add_argument("--zernike-m", type=int, default=2, help="Zernike m index.")
    parser.add_argument("--iterations", type=int, default=200, help="GS iterations.")
    parser.add_argument("--seed", type=int, default=5, help="Random seed.")
    parser.add_argument("--beta", type=float, default=0.8, help="Relaxation factor.")
    parser.add_argument("--gamma", type=float, default=0.9, help="HIO update strength.")
    parser.add_argument("--disable-hio", action="store_true", help="Disable HIO-style correction.")
    parser.add_argument(
        "--save-sim-dir",
        type=Path,
        default=Path("Simulations"),
        help="Directory to save A1/A2/phi_true arrays.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    grid_cfg = GridConfig(n=args.n, dx=args.dx)
    field_cfg = FieldConfig(
        sigma=args.sigma,
        alpha=args.alpha,
        zernike_n=args.zernike_n,
        zernike_m=args.zernike_m,
    )
    gs_cfg = GSConfig(
        n_iters=args.iterations,
        seed=args.seed,
        beta=args.beta,
        use_hio=not args.disable_hio,
        gamma=args.gamma,
    )

    print("Generating synthetic field and measurements...")
    u_true, _, _ = generate_field(grid_cfg, field_cfg)
    a1, a2 = measurements(u_true)
    save_measurements(args.save_sim_dir, a1, a2, np.angle(u_true))

    print("Running Gerchberg-Saxton...")
    u_est, _ = gerchberg_saxton(a1, a2, gs_cfg)

    print("Evaluating reconstruction...")
    results = evaluate_fields(u_true, u_est, grid_cfg.dx)
    print("Fidelity:", results["F"])
    print("Amplitude MSE:", results["amp_mse"])

    print("Plotting results...")
    plot_reconstruction_results(results, u_true)


if __name__ == "__main__":
    main()
