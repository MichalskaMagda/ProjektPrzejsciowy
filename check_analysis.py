import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import label

from terrain.analysis import (
    CLIFF, FLAT, STEEP, TERRAIN_CLASSES, WATER, AnalysisConfig,
    classify_terrain, compute_buildability_map, compute_slope_map,
)
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap

analysis = AnalysisConfig()
profiles = ["flat", "hills", "mountains"]
colors = ["#3b6fb6", "#6abf69", "#d9d36a", "#e08a3c", "#6b4f4f"]
class_ids = sorted(TERRAIN_CLASSES)

fig, axes = plt.subplots(2, 3, figsize=(13, 9))
header = "".join(f"{TERRAIN_CLASSES[k] + ' %':>10}" for k in class_ids)
print(f"{'profile':<11}{header}{'build>=.5 %':>13}{'patches':>9}{'largest %':>11}")
for col, name in enumerate(profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    heightmap = generate_heightmap(config)
    slope = compute_slope_map(heightmap, config)
    terrain = classify_terrain(heightmap, slope, analysis)
    buildability = compute_buildability_map(heightmap, slope, analysis)

    assert terrain.dtype == np.uint8 and set(np.unique(terrain)) <= set(class_ids)
    assert buildability.dtype == np.float32
    assert buildability.min() >= 0.0 and buildability.max() <= 1.0
    assert (buildability[terrain == WATER] == 0.0).all()
    assert np.allclose(buildability[terrain == FLAT], 1.0)
    assert np.allclose(buildability[(terrain == STEEP) | (terrain == CLIFF)], 0.0)

    shares = "".join(f"{(terrain == k).mean() * 100:>10.1f}" for k in class_ids)
    regions, count = label(buildability >= 0.5)
    sizes = np.bincount(regions.ravel())[1:]
    largest = sizes.max() / heightmap.size * 100 if count else 0.0
    patches = int((sizes >= 0.01 * heightmap.size).sum())
    print(f"{name:<11}{shares}{(buildability >= 0.5).mean() * 100:>13.1f}{patches:>9}{largest:>11.1f}")

    axes[0, col].imshow(
        terrain, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, interpolation="nearest"
    )
    axes[0, col].set_title(name)
    image = axes[1, col].imshow(buildability, cmap="RdYlGn", vmin=0, vmax=1)
    axes[0, col].axis("off")
    axes[1, col].axis("off")

print("\nassertions passed")
fig.colorbar(image, ax=axes[1, :], shrink=0.8, label="buildability")
fig.legend(
    handles=[Patch(color=colors[k], label=TERRAIN_CLASSES[k]) for k in class_ids],
    loc="lower center", ncol=len(colors),
)
fig.subplots_adjust(bottom=0.1)
plt.show()