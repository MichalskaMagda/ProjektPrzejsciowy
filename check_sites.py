import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import Circle

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.suitability import SettlementConfig, select_sites

settlements = SettlementConfig()
analysis = AnalysisConfig()
KEYS = {"id", "kind", "row", "col", "x", "y", "radius", "elevation", "slope", "suitability"}


def assert_valid(sites, config):
    spacing = config.world_size / (config.size - 1)
    assert [s["id"] for s in sites] == list(range(len(sites)))
    assert sum(s["kind"] == "large" for s in sites) <= 1
    if sites:
        assert sites[0]["kind"] == "large"
    assert len(sites) <= 1 + settlements.small_count
    for s in sites:
        assert set(s) == KEYS
        assert s["suitability"] >= settlements.min_suitability
        assert s["radius"] <= s["x"] <= config.world_size - s["radius"]
        assert s["radius"] <= s["y"] <= config.world_size - s["radius"]
        assert np.isclose(s["x"], s["col"] * spacing) and np.isclose(s["y"], s["row"] * spacing)
    for i, a in enumerate(sites):
        for b in sites[i + 1:]:
            gap = np.hypot(a["x"] - b["x"], a["y"] - b["y"]) - a["radius"] - b["radius"]
            assert gap >= settlements.min_gap - 1e-6


base = TerrainConfig()
flat_height = np.full((base.size, base.size), 0.5, dtype=np.float32)
uniform = analyze_terrain(flat_height, base, analysis)
uniform_sites = select_sites(flat_height, uniform["slope_map"], uniform["buildability_map"], base, settlements)
assert_valid(uniform_sites, base)
assert len(uniform_sites) == 1 + settlements.small_count
empty_sites = select_sites(
    flat_height, uniform["slope_map"], np.zeros_like(flat_height), base, settlements
)
assert empty_sites == []
print("uniform map:", len(uniform_sites), "sites; unbuildable map:", len(empty_sites), "sites")
print()

profiles = ["flat", "hills", "mountains"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
light = LightSource(azdeg=315, altdeg=45)
print(f"{'profile':<11}{'id':>3} {'kind':<6}{'x':>7}{'y':>7}{'elev':>7}{'slope':>7}{'score':>7}")
for ax, name in zip(axes, profiles):
    config = TerrainConfig.from_json(f"configs/{name}.json")
    heightmap = generate_heightmap(config)
    maps = analyze_terrain(heightmap, config, analysis)
    sites = select_sites(heightmap, maps["slope_map"], maps["buildability_map"], config, settlements)
    again = select_sites(heightmap, maps["slope_map"], maps["buildability_map"], config, settlements)
    assert sites == again
    assert_valid(sites, config)
    for s in sites:
        print(
            f"{name:<11}{s['id']:>3} {s['kind']:<6}{s['x']:>7.1f}{s['y']:>7.1f}"
            f"{s['elevation']:>7.1f}{s['slope']:>7.2f}{s['suitability']:>7.3f}"
        )
    if len(sites) < 1 + settlements.small_count:
        print(f"{name:<11}only {len(sites)} of {1 + settlements.small_count} sites placed")
    spacing = config.world_size / (config.size - 1)
    shade = light.hillshade(heightmap * config.height_scale, vert_exag=3, dx=spacing, dy=spacing)
    extent = (0, config.world_size, config.world_size, 0)
    ax.imshow(shade, cmap="gray", extent=extent)
    ax.imshow(maps["buildability_map"], cmap="RdYlGn", vmin=0, vmax=1, alpha=0.35, extent=extent)
    for s in sites:
        color = "blue" if s["kind"] == "large" else "magenta"
        ax.add_patch(Circle((s["x"], s["y"]), s["radius"], fill=False, color=color, lw=2))
        ax.text(s["x"], s["y"], str(s["id"]), color=color, ha="center", va="center", fontsize=10)
    ax.set_title(f"{name}: {len(sites)} sites")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
fig.tight_layout()
fig.savefig("output/check_sites.png", dpi=100)
plt.show()
