"""python experiments/terrain_search_study.py: CMA-ES vs random search for TerrainConfig, 3 target terrains.

Stage 1: CMA-ES and random search on 128 samples (same spacing), 120 evaluations each, train seeds 1, 2.
Stage 2: CMA-ES refine at 256 from the stage-1 best, 45 evaluations, sigma 0.1.
Validation: unseen seeds 11-15 at 256, also for the hand-made profiles.
Writes output/terrain_search.json and configs/searched_<target>.json (~10 min).
`methods` argument: CMA-ES vs random, 3 runs each -> output/terrain_search_methods.json (~15 min).
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.terrain_search import BOUNDS, CLASSES, encode, search, terrain_stats

ANALYSIS = AnalysisConfig.from_json(ROOT / "configs/analysis.json")
DEFAULTS = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
PROFILES = ("default", "flat", "hills", "mountains", "forest", "mixed")
TARGETS = {
    "lakes": [10, 30, 40, 15, 5],
    "plains": [5, 60, 30, 5, 0],
    "alpine": [3, 15, 35, 30, 17],
}
VALIDATION = tuple(range(11, 16))
OUTPUT = ROOT / "output/terrain_search.json"
METHODS_OUTPUT = ROOT / "output/terrain_search_methods.json"


def profile(name):
    own = {} if name == "default" else json.loads((ROOT / f"configs/{name}.json").read_text(encoding="utf-8"))
    return TerrainConfig(**{**DEFAULTS, **own})


def validate(config):
    stats = np.mean([terrain_stats(replace(config, seed=s), ANALYSIS) for s in VALIDATION], axis=0)
    return stats.tolist()


def rmse(stats, target):
    return float(np.sqrt(np.mean((np.asarray(stats) - np.asarray(target)) ** 2)))


def main():
    base = TerrainConfig(**DEFAULTS)
    hand = {name: validate(profile(name)) for name in PROFILES}
    result = {"classes": CLASSES, "bounds": BOUNDS, "validation_seeds": VALIDATION, "hand": hand, "targets": {}}
    for target_name, target in TARGETS.items():
        start = time.perf_counter()
        coarse, coarse_history = search(target, base, ANALYSIS, evaluations=120)
        _, random_history = search(target, base, ANALYSIS, evaluations=120, method="random")
        fine, fine_history = search(target, base, ANALYSIS, size=base.size, evaluations=45, x0=encode(coarse),
                                    sigma0=0.1, seed=1)
        stats = {"coarse": validate(coarse), "fine": validate(fine)}
        best_hand = min(PROFILES, key=lambda name: rmse(hand[name], target))
        params = {name: getattr(fine, name) for name in BOUNDS}
        result["targets"][target_name] = {
            "target": target, "best_hand": best_hand, "hand_rmse": {n: rmse(s, target) for n, s in hand.items()},
            "coarse_history": coarse_history, "random_history": random_history, "fine_history": fine_history,
            "coarse_params": {name: getattr(coarse, name) for name in BOUNDS}, "params": params,
            "validation": stats, "validation_rmse": {k: rmse(v, target) for k, v in stats.items()},
            "seconds": time.perf_counter() - start,
        }
        (ROOT / f"configs/searched_{target_name}.json").write_text(
            json.dumps({k: round(v, 4) for k, v in params.items()}, indent=4) + "\n", encoding="utf-8")
        print(f"{target_name}: hand {best_hand} {rmse(hand[best_hand], target):.2f} pp, coarse "
              f"{rmse(stats['coarse'], target):.2f}, fine {rmse(stats['fine'], target):.2f}, random(128) "
              f"{random_history[-1]['best_loss']:.2f} vs cma(128) {coarse_history[-1]['best_loss']:.2f}, "
              f"{time.perf_counter() - start:.0f} s", flush=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"-> {OUTPUT}")


def compare_methods(repeats=3, evaluations=120):
    """CMA-ES vs random search on 128 samples, several run seeds per target: best training loss curves."""
    base = TerrainConfig(**DEFAULTS)
    curves = {}
    for target_name, target in TARGETS.items():
        for method in ("cmaes", "random"):
            for run in range(repeats):
                _, history = search(target, base, ANALYSIS, evaluations=evaluations, method=method, seed=100 + run)
                curves.setdefault(target_name, {}).setdefault(method, []).append([h["best_loss"] for h in history])
                print(target_name, method, run, f"{history[-1]['best_loss']:.2f}", flush=True)
    METHODS_OUTPUT.parent.mkdir(exist_ok=True)
    METHODS_OUTPUT.write_text(json.dumps(curves), encoding="utf-8")
    print(f"-> {METHODS_OUTPUT}")


if __name__ == "__main__":
    compare_methods() if sys.argv[1:] == ["methods"] else main()
