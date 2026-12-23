import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

from terrain.analysis import AnalysisConfig, resolve_water_level
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap

absolute = AnalysisConfig.from_json("configs/analysis.json")
fraction = AnalysisConfig.from_json("configs/analysis_water_fraction.json")
defaults = json.loads(open("configs/default.json", encoding="utf-8").read())
profiles = ["flat", "hills", "mountains", "forest", "mixed"]
seeds = range(12345, 12355)


def profile(name, seed):
    own = json.loads(open(f"configs/{name}.json", encoding="utf-8").read())
    return TerrainConfig(**{**defaults, **own, "seed": seed})


def water_stats(heightmap, analysis):
    mask = heightmap < analysis.water_level
    sizes = np.bincount(label(mask)[0].ravel())[1:]
    return mask.mean() * 100, len(sizes), int((sizes < 10).sum())


try:
    AnalysisConfig(water_fraction=1.0)
except ValueError:
    pass
else:
    raise AssertionError("water_fraction=1.0 accepted")

heightmap = generate_heightmap(profile("flat", 12345))
assert resolve_water_level(heightmap, absolute) == absolute
resolved = resolve_water_level(heightmap, fraction)
assert resolve_water_level(heightmap, resolved) == resolved
assert AnalysisConfig(**resolved.to_dict()) == resolved

print(f"{'profile':<11}{'mode':<10}{'water % mean':>13}{'sd':>6}{'min':>6}{'max':>6}{'bodies':>8}{'<10 cells':>10}{'level':>7}")
for name in profiles:
    for mode, analysis in (("absolute", absolute), ("fraction", fraction)):
        rows = []
        for seed in seeds:
            heightmap = generate_heightmap(profile(name, seed))
            resolved = resolve_water_level(heightmap, analysis)
            share, bodies, tiny = water_stats(heightmap, resolved)
            if mode == "fraction":
                assert abs(share - fraction.water_fraction * 100) <= 0.1, (name, seed, share)
            rows.append((share, bodies, tiny, resolved.water_level))
        share, bodies, tiny, level = np.array(rows).T
        print(
            f"{name:<11}{mode:<10}{share.mean():>13.1f}{share.std():>6.1f}{share.min():>6.1f}{share.max():>6.1f}"
            f"{bodies.mean():>8.1f}{tiny.mean():>10.1f}{level.mean():>7.3f}"
        )
print("\nwater checks passed")

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for col, seed in enumerate((12345, 12346, 12347)):
    heightmap = generate_heightmap(profile("flat", seed))
    for row, (mode, analysis) in enumerate((("absolute", absolute), ("fraction", fraction))):
        resolved = resolve_water_level(heightmap, analysis)
        mask = heightmap < resolved.water_level
        axes[row, col].imshow(heightmap, cmap="terrain", vmin=0, vmax=0.3)
        axes[row, col].imshow(np.ma.masked_where(~mask, mask), cmap="winter", alpha=0.9)
        axes[row, col].set_title(f"flat seed {seed}, {mode}: {mask.mean() * 100:.1f} %", fontsize=9)
        axes[row, col].axis("off")
plt.tight_layout()
plt.show()
