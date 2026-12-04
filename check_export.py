import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from terrain.analysis import (
    CLIFF, FLAT, GENTLE, STEEP, TERRAIN_CLASSES, WATER, AnalysisConfig, analyze_terrain,
)
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap

directory = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/mountains')
metadata = json.loads((directory / 'terrain.json').read_text(encoding='utf-8'))
assert metadata['format_version'] == 2
config = TerrainConfig(**metadata['config'])
analysis = AnalysisConfig(**metadata['analysis'])
size = metadata['resolution']
spacing = metadata['world']['sample_spacing']
height_scale = metadata['world']['height_scale']

arrays = {}
for filename, info in metadata['files'].items():
    if not filename.endswith('.npy'):
        continue
    array = np.load(directory / filename)
    assert str(array.dtype) == info['dtype'], filename
    assert list(array.shape) == info['shape'], filename
    assert np.isfinite(array).all(), filename
    arrays[filename[:-4]] = array
print('files match terrain.json:', ', '.join(arrays))

heightmap = arrays['heightmap']
slope = arrays['slope_map']
terrain = arrays['terrain_type_map']
buildability = arrays['buildability_map']

assert np.array_equal(heightmap, generate_heightmap(config))
for name, array in analyze_terrain(heightmap, config, analysis).items():
    assert np.array_equal(arrays[name], array), name
print('config in terrain.json reproduces all maps exactly')

png = np.asarray(Image.open(directory / 'heightmap.png'))
png_error = float(np.abs(png / 255.0 - heightmap).max())
assert png_error <= 0.5 / 255 + 1e-6
print(f'png max error: {png_error:.5f} (limit {0.5 / 255:.5f})')

legend = {int(key): name for key, name in metadata['terrain_classes'].items()}
assert legend == TERRAIN_CLASSES
assert (buildability[terrain == WATER] == 0).all()
assert (heightmap[terrain == WATER] < analysis.water_level).all()
assert (heightmap[terrain != WATER] >= analysis.water_level).all()
bounds = {
    FLAT: (0.0, analysis.flat_max_slope),
    GENTLE: (analysis.flat_max_slope, analysis.gentle_max_slope),
    STEEP: (analysis.gentle_max_slope, analysis.steep_max_slope),
    CLIFF: (analysis.steep_max_slope, 90.0),
}
for class_id, (low, high) in bounds.items():
    values = slope[terrain == class_id]
    if values.size:
        assert values.min() >= low and values.max() <= high, legend[class_id]
assert np.allclose(buildability[terrain == FLAT], 1.0)
assert (buildability[(terrain == STEEP) | (terrain == CLIFF)] == 0).all()
land = terrain != WATER
order = np.argsort(slope[land])
assert (np.diff(buildability[land][order]) <= 1e-6).all()
print('class, slope and buildability maps are mutually consistent')

rng = np.random.default_rng(0)
elevation = heightmap.astype(np.float64) * height_scale
worst = 0.0
for row, col in rng.integers(1, size - 1, size=(8, 2)):
    d_row = (elevation[row + 1, col] - elevation[row - 1, col]) / (2 * spacing)
    d_col = (elevation[row, col + 1] - elevation[row, col - 1]) / (2 * spacing)
    expected = np.degrees(np.arctan(np.hypot(d_row, d_col)))
    worst = max(worst, abs(expected - float(slope[row, col])))
assert worst < 1e-3
print(f'hand-computed slope at 8 points, max difference: {worst:.1e} deg')

print(f'elevation range: {heightmap.min() * height_scale:.1f} to {heightmap.max() * height_scale:.1f} world units')
print('class shares %:', {legend[k]: round(float((terrain == k).mean() * 100), 1) for k in sorted(legend)})
print('all checks passed')

colors = ['#3b6fb6', '#6abf69', '#d9d36a', '#e08a3c', '#6b4f4f']
light = LightSource(azdeg=315, altdeg=45)
shade = light.shade(
    heightmap, cmap=plt.cm.terrain, vmin=-0.4, vmax=1.0, vert_exag=height_scale,
    dx=spacing, dy=spacing, blend_mode='soft',
)
gray = light.hillshade(heightmap, vert_exag=height_scale, dx=spacing, dy=spacing)
overlay = ListedColormap(colors)(terrain)[..., :3] * (0.45 + 0.55 * gray[..., None])

fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
axes[0, 0].imshow(shade)
axes[0, 0].set_title('heightmap (hillshade)')
axes[0, 1].imshow(overlay)
axes[0, 1].set_title('terrain classes')
image = axes[0, 2].imshow(slope, cmap='magma', vmin=0, vmax=45)
axes[0, 2].set_title('slope [deg]')
fig.colorbar(image, ax=axes[0, 2], shrink=0.8)
image = axes[1, 0].imshow(buildability, cmap='RdYlGn', vmin=0, vmax=1)
axes[1, 0].set_title('buildability')
fig.colorbar(image, ax=axes[1, 0], shrink=0.8)
for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0]):
    ax.axis('off')
axes[1, 1].hist(slope.ravel(), bins=90, range=(0, 90), color='#555555')
for limit in (analysis.flat_max_slope, analysis.gentle_max_slope, analysis.steep_max_slope):
    axes[1, 1].axvline(limit, color='red', linestyle='--', linewidth=1)
axes[1, 1].set_yscale('log')
axes[1, 1].set_title('slope distribution (red = class thresholds)')
axes[1, 1].set_xlabel('slope [deg]')
transect = size // 2
axes[1, 2].plot(np.arange(size) * spacing, heightmap[transect] * height_scale, color='#3a6b35')
axes[1, 2].set_title(f'elevation profile, row {transect}')
axes[1, 2].set_xlabel('x [world units]')
axes[1, 2].set_ylabel('elevation [world units]')
fig.legend(
    handles=[Patch(color=colors[k], label=legend[k]) for k in sorted(legend)],
    loc='lower center', ncol=len(legend),
)
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(directory / 'preview.png', dpi=120)
plt.show()