"""Inverse procedural modelling: search TerrainConfig so generated terrain hits target statistics.

Optimization (CMA-ES from terrain/cmaes.py, random search as a baseline), not a trained model.
Statistics are terrain class shares in percent (water, flat, gentle, steep, cliff). The search runs
on a smaller map with the same sample spacing (cheap), the result is checked at full size on unseen seeds.
"""
from dataclasses import replace

import numpy as np

from terrain.analysis import analyze_terrain
from terrain.cmaes import CMAES
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap

CLASSES = ("water", "flat", "gentle", "steep", "cliff")
BOUNDS = {
    "base_amplitude": (0.05, 0.6),
    "mountain_height": (0.0, 0.8),
    "mountain_coverage": (0.0, 0.8),
    "persistence": (0.3, 0.7),
    "scale": (30.0, 150.0),
    "mountain_scale": (30.0, 150.0),
    "mask_scale": (60.0, 300.0),
}


def decode(x, base: TerrainConfig) -> TerrainConfig:
    values = {name: low + float(np.clip(v, 0, 1)) * (high - low) for v, (name, (low, high)) in zip(x, BOUNDS.items())}
    values["mountain_height"] = min(values["mountain_height"], 1.0 - values["base_amplitude"])
    return replace(base, **values)


def encode(config: TerrainConfig) -> np.ndarray:
    return np.array([(getattr(config, name) - low) / (high - low) for name, (low, high) in BOUNDS.items()]).clip(0, 1)


def at_size(config: TerrainConfig, size: int) -> TerrainConfig:
    """Same sample spacing (so same slopes) on a smaller or larger map."""
    spacing = config.world_size / (config.size - 1)
    return replace(config, size=size, world_size=spacing * (size - 1))


def terrain_stats(config: TerrainConfig, analysis) -> np.ndarray:
    heightmap = generate_heightmap(config)
    types = analyze_terrain(heightmap, config, analysis)["terrain_type_map"]
    return np.bincount(types.ravel(), minlength=len(CLASSES))[: len(CLASSES)] / types.size * 100.0


def loss(config: TerrainConfig, analysis, target, seeds) -> float:
    """RMSE in percentage points between mean class shares over seeds and the target."""
    stats = np.mean([terrain_stats(replace(config, seed=s), analysis) for s in seeds], axis=0)
    return float(np.sqrt(np.mean((stats - np.asarray(target)) ** 2)))


def search(target, base: TerrainConfig, analysis, seeds=(1, 2), size=128, evaluations=160,
           method="cmaes", seed=0, x0=None, sigma0=0.3):
    """Returns (best_config at base size, history): history = list of dicts per evaluation
    (evaluation, loss, best_loss, generation, x)."""
    small = at_size(base, size or base.size)
    rng = np.random.default_rng(seed)
    history, best = [], (np.inf, None)
    es = CMAES(encode(base) if x0 is None else x0, sigma0=sigma0, seed=seed) if method == "cmaes" else None
    generation = 0
    while len(history) < evaluations:
        batch = es.ask() if es else rng.random((8, len(BOUNDS)))
        losses = []
        for x in batch:
            value = loss(decode(x, small), analysis, target, seeds)
            losses.append(value)
            if value < best[0]:
                best = (value, x.copy())
            history.append({"evaluation": len(history) + 1, "loss": value, "best_loss": best[0],
                            "generation": generation, "x": x.tolist()})
        if es:
            es.tell(np.array(losses))
        generation += 1
    return decode(best[1], base), history
