import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.validation import validate_heightmap

profiles = ["flat", "hills", "mountains"]
light = LightSource(azdeg=315, altdeg=45)
fig, axes = plt.subplots(1, len(profiles), figsize=(14, 5))
print(f"{'profile':<11}{'max h':>7}{'mean h':>8}{'slope':>8}{'steep %':>9}")
for ax, name in zip(axes, profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    heightmap = generate_heightmap(config)
    validate_heightmap(heightmap, config)
    spacing = config.world_size / (config.size - 1)
    gy, gx = np.gradient(heightmap)
    slope = np.hypot(gx, gy) * config.height_scale / spacing
    print(
        f"{name:<11}{heightmap.max():>7.2f}{heightmap.mean():>8.3f}"
        f"{slope.mean():>8.3f}{(slope > 0.5).mean() * 100:>9.1f}"
    )
    shaded = light.shade(
        heightmap, cmap=plt.cm.terrain, vmin=0.0, vmax=1.0,
        vert_exag=config.height_scale, dx=spacing, dy=spacing, blend_mode="soft",
    )
    ax.imshow(shaded)
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.show()