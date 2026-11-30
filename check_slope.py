import matplotlib.pyplot as plt
import numpy as np

from terrain.analysis import compute_slope_map
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
''' liczy nachylenia dla profili. Kolumna >26.6° dla testu daje dokładnie te same odsetki co steep % '''

ramp_config = TerrainConfig(size=101, world_size=100.0, height_scale=100.0)
ramp = np.tile(np.linspace(0.0, 1.0, 101, dtype=np.float32), (101, 1))
print("ramp 45 deg:", np.allclose(compute_slope_map(ramp, ramp_config), 45.0, atol=1e-3))
flat = np.zeros((101, 101), dtype=np.float32)
print("flat 0 deg:", np.allclose(compute_slope_map(flat, ramp_config), 0.0))
print()

threshold = float(np.degrees(np.arctan(0.5)))
profiles = ["flat", "hills", "mountains"]
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
print(f"{'profile':<11}{'mean':>7}{'p95':>7}{'max':>7}{'>10 deg %':>11}{'>26.6 deg %':>13}")
for ax, name in zip(axes, profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    slope = compute_slope_map(generate_heightmap(config), config)
    print(
        f"{name:<11}{slope.mean():>7.1f}{np.percentile(slope, 95):>7.1f}{slope.max():>7.1f}"
        f"{(slope > 10).mean() * 100:>11.1f}{(slope > threshold).mean() * 100:>13.1f}"
    )
    image = ax.imshow(slope, cmap="magma", vmin=0, vmax=45)
    ax.set_title(name)
    ax.axis("off")
fig.colorbar(image, ax=axes, shrink=0.8, label="slope [deg]")
plt.show()