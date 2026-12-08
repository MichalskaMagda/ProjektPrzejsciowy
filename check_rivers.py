import time
import matplotlib.pyplot as plt
import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers


analysis = AnalysisConfig.from_json("configs/analysis.json")
profiles = ["flat", "hills", "forest", "mountains", "mixed"]

print(f"{'profile':<11}{'river %':>9}{'time [s]':>10}")
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for ax, name in zip(axes, profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    heightmap = generate_heightmap(config)

    t0 = time.perf_counter()
    rivers = generate_rivers(heightmap, config, analysis)
    dt = time.perf_counter() - t0


    assert rivers.shape == heightmap.shape, f"Zły kształt dla {name}"
    assert rivers.dtype == np.uint8, f"Zły typ dla {name}"
    assert set(np.unique(rivers)).issubset({0, 1}), f"Wartości poza {{0, 1}} dla {name}"
    assert np.array_equal(rivers, generate_rivers(heightmap, config, analysis)), f"Brak powtarzalności dla {name}"

    print(f"{name:<11}{rivers.mean() * 100:>9.2f}{dt:>10.3f}")

    ax.imshow(heightmap, cmap="terrain")
    river_overlay = np.ma.masked_where(rivers == 0, rivers)
    ax.imshow(river_overlay, cmap="winter", alpha=0.95)
    ax.set_title(f"{name}\n({rivers.mean() * 100:.2f}%)")
    ax.axis("off")

print("\nall river checks passed")
plt.tight_layout()
plt.show()