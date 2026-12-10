import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.routing import (
    plan_mst_routes,
    plan_pairwise_routes,
    plan_route,
    route_cost,
)
from terrain.suitability import SettlementConfig, select_sites, select_sites_genetic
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

river_map = np.zeros_like(maps["rivers_map"], dtype=np.uint8)
river_map[start] = 1
river_map[goal] = 1
river_path, river_cost = plan_route(
    start,
    goal,
    heightmap,
    maps["slope_map"],
    river_map,
    empty_vegetation,
    analysis,
    config,
)
assert river_path
assert river_cost >= cost

synthetic_height = np.full((3, 3), 0.5, dtype=np.float32)
synthetic_slope = np.zeros((3, 3), dtype=np.float32)
synthetic_empty = np.zeros((3, 3), dtype=np.uint8)
synthetic_vegetation = np.zeros((3, 3), dtype=np.float32)
base_cost = route_cost(
    (1, 1),
    (1, 2),
    synthetic_height,
    synthetic_slope,
    synthetic_empty,
    synthetic_vegetation,
    analysis,
    config,
)
river_one = np.zeros((3, 3), dtype=np.uint8)
river_one[1, 2] = 1
river_cost_one = route_cost(
    (1, 1),
    (1, 2),
    synthetic_height,
    synthetic_slope,
    river_one,
    synthetic_vegetation,
    analysis,
    config,
)
assert np.isclose(river_cost_one, base_cost + analysis.bridge_cost)

crossing_height = np.full((7, 7), 0.5, dtype=np.float32)
crossing_slope = np.zeros((7, 7), dtype=np.float32)
crossing_rivers = np.zeros((7, 7), dtype=np.uint8)
crossing_rivers[3, 1:6] = 1
crossing_vegetation = np.zeros((7, 7), dtype=np.float32)
crossing_path, crossing_cost = plan_route(
    (3, 0),
    (3, 6),
    crossing_height,
    crossing_slope,
    crossing_rivers,
    crossing_vegetation,
    analysis,
    config,
)
river_cells = sum(
    1 for row, col in crossing_path
    if crossing_rivers[row, col] > 0
)
assert river_cells <= 2

sites = select_sites(
    heightmap,
    maps["slope_map"],
    maps["buildability_map"],
    config,
    SettlementConfig(),
)
assert len(sites) == 4
genetic_sites = select_sites_genetic(
    heightmap,
    maps["slope_map"],
    maps["buildability_map"],
    config,
    SettlementConfig(),
)
assert len(genetic_sites) == 4
pairwise_routes, pairwise_map = plan_pairwise_routes(
    genetic_sites,
    heightmap,
    maps["slope_map"],
    maps["rivers_map"],
    maps["vegetation_map"],
    analysis,
    config,
)
assert len(pairwise_routes) <= 6
assert pairwise_map.shape == heightmap.shape
mst_routes, mst_map = plan_mst_routes(
    genetic_sites,
    heightmap,
    maps["slope_map"],
    maps["rivers_map"],
    maps["vegetation_map"],
    analysis,
    config,
)
assert len(mst_routes) == len(genetic_sites) - 1
assert mst_map.shape == heightmap.shape
assert len(genetic_sites) == len({(site["row"], site["col"]) for site in genetic_sites})
for site in sites + genetic_sites:
    assert heightmap[site["row"], site["col"]] >= analysis.water_level
    assert maps["rivers_map"][site["row"], site["col"]] == 0

print(f"route length: {len(path)} cells")
print(f"route cost: {cost:.2f}")
print("A* route checks passed")
