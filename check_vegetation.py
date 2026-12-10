import time
import matplotlib.pyplot as plt
import numpy as np

from terrain.analysis import AnalysisConfig, compute_slope_map
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.vegetation import generate_vegetation


analysis = AnalysisConfig.from_json("configs/analysis.json")
profiles = ["flat", "hills", "forest", "mountains", "mixed"]

print(f"{'profile':<11}{'veg >0.5 %':>12}{'mean':>8}{'time [s]':>10}")
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for ax, name in zip(axes, profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    heightmap = generate_heightmap(config)
    slope_map = compute_slope_map(heightmap, config)
    rivers_map = generate_rivers(heightmap, config, analysis)

    t0 = time.perf_counter()
    veg = generate_vegetation(heightmap, slope_map, rivers_map, config, analysis)
    dt = time.perf_counter() - t0

    assert veg.shape == heightmap.shape, f"Zły kształt dla {name}"
    assert veg.dtype == np.float32, f"Zły typ dla {name}"
    assert not np.isnan(veg).any(), f"Wykryto NaN dla {name}"
    assert veg.min() >= 0.0 and veg.max() <= 1.0, f"Wartości poza [0, 1] dla {name}"
    assert np.all(veg[heightmap < analysis.water_level] == 0.0), f"Roślinność pod wodą w {name}"
    assert np.all(veg[rivers_map > 0] == 0.0), f"Roślinność na rzece w {name}"
    assert np.all(veg[slope_map > config.vegetation_max_slope] == 0.0), f"Roślinność na klifie w {name}"
    assert np.array_equal(veg, generate_vegetation(heightmap, slope_map, rivers_map, config, analysis)), f"Brak powtarzalności w {name}"

    cov_50 = (veg > 0.5).mean() * 100
    print(f"{name:<11}{cov_50:>11.1f}%{veg.mean():>8.2f}{dt:>10.3f}")

    ax.imshow(heightmap, cmap="gray", alpha=0.55)
    veg_overlay = np.ma.masked_where(veg <= 0.05, veg)
    ax.imshow(veg_overlay, cmap="Greens", vmin=0, vmax=1, alpha=0.8)
    river_overlay = np.ma.masked_where(rivers_map == 0, rivers_map)
    ax.imshow(river_overlay, cmap="winter", alpha=0.95)
    ax.set_title(f"{name}\n(veg >0.5: {cov_50:.1f}%)")
    ax.axis("off")

print("\nall vegetation checks passed")
plt.tight_layout()
plt.show()