import matplotlib.pyplot as plt
import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.suitability import SettlementConfig, compute_site_suitability, disc_kernel

settlements = SettlementConfig()
analysis = AnalysisConfig()

uniform_config = TerrainConfig()
uniform = np.ones((uniform_config.size, uniform_config.size), dtype=np.float32)
site = compute_site_suitability(uniform, uniform_config, settlements.large_radius)
center = uniform_config.size // 2
assert np.isclose(disc_kernel(5).sum(), 1.0)
assert np.isclose(site[center, center], 1.0, atol=1e-5)
assert 0.2 < site[0, 0] < 0.35
print("uniform map: center", round(float(site[center, center]), 3), "corner", round(float(site[0, 0]), 3))
print()

profiles = ["flat", "hills", "mountains"]
fig, axes = plt.subplots(3, 3, figsize=(12, 11))
print(f"{'profile':<11}{'footprint':<12}{'max':>6}{'>=0.7 %':>9}{'>=0.9 %':>9}")
for row, name in enumerate(profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    heightmap = generate_heightmap(config)
    buildability = analyze_terrain(heightmap, config, analysis)["buildability_map"]
    layers = [
        ("buildability", buildability),
        ("large city", compute_site_suitability(buildability, config, settlements.large_radius)),
        ("small city", compute_site_suitability(buildability, config, settlements.small_radius)),
    ]
    for col, (label, layer) in enumerate(layers):
        ax = axes[row, col]
        image = ax.imshow(layer, cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_title(f"{name}: {label}", fontsize=9)
        ax.axis("off")
        if col > 0:
            print(
                f"{name:<11}{label:<12}{layer.max():>6.2f}"
                f"{(layer >= 0.7).mean() * 100:>9.1f}{(layer >= 0.9).mean() * 100:>9.1f}"
            )
fig.colorbar(image, ax=axes, shrink=0.6, label="score")
plt.show()