import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.routing import plan_route
from terrain.suitability import SettlementConfig, select_sites
from terrain.vegetation import generate_vegetation


config = TerrainConfig(size=64, seed=12345)
analysis = AnalysisConfig()
heightmap = generate_heightmap(config)
maps = analyze_terrain(heightmap, config, analysis)
maps["rivers_map"] = generate_rivers(heightmap, config, analysis)
maps["vegetation_map"] = generate_vegetation(
    heightmap,
    maps["slope_map"],
    maps["rivers_map"],
    config,
    analysis,
)

empty_rivers = np.zeros_like(maps["rivers_map"])
empty_vegetation = np.zeros_like(maps["vegetation_map"])
buildable = np.argwhere(maps["buildability_map"] >= 0.99)
assert len(buildable) >= 2
start = tuple(int(value) for value in buildable[0])
goal = tuple(int(value) for value in buildable[-1])
path, cost = plan_route(
    start,
    goal,
    heightmap,
    maps["slope_map"],
    empty_rivers,
    empty_vegetation,
    analysis,
    config,
)
assert path[0] == start
assert path[-1] == goal
assert cost >= 0.0
assert np.isfinite(cost)

blocked_rivers = np.ones_like(maps["rivers_map"], dtype=np.uint8)
blocked_rivers[0, :] = 0
blocked_rivers[:, 0] = 0
blocked_path, blocked_cost = plan_route(
    start,
    goal,
    heightmap,
    maps["slope_map"],
    blocked_rivers,
    empty_vegetation,
    analysis,
    config,
)
assert blocked_path == []
assert blocked_cost == float("inf")

sites = select_sites(
    heightmap,
    maps["slope_map"],
    maps["buildability_map"],
    config,
    SettlementConfig(),
)
assert len(sites) <= 4

print(f"route length: {len(path)} cells")
print(f"route cost: {cost:.2f}")
print("A* route checks passed")
