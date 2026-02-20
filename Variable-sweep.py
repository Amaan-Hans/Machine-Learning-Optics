import argparse

from quantum_computing_optics.sweep import run_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a parameter sweep for GS reconstruction.")
    parser.add_argument("--output-dir", default=None, help="Optional output folder. Defaults to timestamped Runs/run_*/")
    parser.add_argument("--iterations", type=int, default=250, help="GS iterations per experiment.")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = run_sweep(root=args.output_dir, n_iters=args.iterations, workers=args.workers)
    print(f"Sweep complete: {out}")


if __name__ == "__main__":
    main()
