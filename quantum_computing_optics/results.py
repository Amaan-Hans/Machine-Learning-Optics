from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def load_experiments(base_dir: str = "Runs") -> List[Dict]:
    experiments: List[Dict] = []
    for root, _, files in __import__("os").walk(base_dir):
        if "metadata.json" in files:
            path = Path(root) / "metadata.json"
            with path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
            metadata["folder"] = str(Path(root))
            experiments.append(metadata)
    return experiments


def select_experiment(experiments: List[Dict], alpha: float, sigma: float, beta: float, n: int, m: int) -> Dict:
    best = None
    best_dist = float("inf")
    for exp in experiments:
        dist = (
            abs(exp["alpha"] - alpha)
            + abs(exp["sigma"] - sigma)
            + abs(exp["beta"] - beta)
            + abs(exp["n"] - n)
            + abs(exp["m"] - m)
        )
        if dist < best_dist:
            best = exp
            best_dist = dist
    return best

