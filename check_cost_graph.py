import time

import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.cost_graph import build_cost_graph, path_to, shortest_from, with_roads
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.routing import plan_route, route_cost
from terrain.vegetation import generate_vegetation

analysis = AnalysisConfig.from_json("configs/analysis.json")
config = TerrainConfig.from_json("configs/mountains.json")
heightmap = generate_heightmap(config)
maps = analyze_terrain(heightmap, config, analysis)
rivers = generate_rivers(heightmap, config, analysis)
vegetation = generate_vegetation(heightmap, maps["slope_map"], rivers, config, analysis)
args = (heightmap, maps["slope_map"], rivers, vegetation, analysis)

start = time.perf_counter()
graph = build_cost_graph(*args)
build_s = time.perf_counter() - start

rng = np.random.default_rng(0)
checked = 0
while checked < 2000:
    row, col = rng.integers(1, config.size - 1, size=2)
    dr, dc = rng.integers(-1, 2, size=2)
    if (dr, dc) == (0, 0):
        continue
    expected = route_cost((row, col), (row + dr, col + dc), *args[:4], analysis, config)
    actual = graph[row * config.size + col, (row + dr) * config.size + col + dc]
    if expected is None:
        assert actual == 0.0
    else:
        assert np.isclose(actual, expected, rtol=1e-5), (row, col, dr, dc, actual, expected)
    checked += 1
print(f"2000 random edges equal routing.route_cost; graph build {build_s:.2f} s")

land = np.argwhere(heightmap >= analysis.water_level)
pairs = [tuple(land[i]) for i in rng.choice(len(land), size=6, replace=False)]
start = time.perf_counter()
costs, predecessors = shortest_from(graph, pairs[:3], heightmap.shape)
dijkstra_s = time.perf_counter() - start
astar_s = 0.0
for k, (source, target) in enumerate(zip(pairs[:3], pairs[3:])):
    t0 = time.perf_counter()
    astar_path, _ = plan_route(source, target, *args[:4], analysis, config)
    astar_s += time.perf_counter() - t0
    astar_cost = sum(route_cost(a, b, *args[:4], analysis, config) for a, b in zip(astar_path, astar_path[1:]))
    path = path_to(predecessors[k], source, target, heightmap.shape)
    path_cost = sum(route_cost(a, b, *args[:4], analysis, config) for a, b in zip(path, path[1:]))
    assert path[0] == source and path[-1] == target
    assert np.isclose(path_cost, costs[k, target[0] * config.size + target[1]], rtol=1e-6)
    assert path_cost <= astar_cost + 1e-6
    print(f"pair {k}: dijkstra {path_cost:8.1f}  A* path {astar_cost:8.1f}")
print(f"3 one-to-all Dijkstra {dijkstra_s:.2f} s vs 3 A* {astar_s:.2f} s")

road = np.zeros(heightmap.shape, dtype=bool)
road[100, 50:200] = True
cheap = build_cost_graph(*args, road_mask=road, road_factor=0.1)
assert np.isclose(cheap[100 * config.size + 60, 100 * config.size + 61], 0.1 * graph[100 * config.size + 60, 100 * config.size + 61])
assert path_to(predecessors[0], pairs[0], pairs[0], heightmap.shape) == [pairs[0]]
island = np.full((5, 5), 0.5, dtype=np.float32)
island[:, 2] = 0.0
zeros = np.zeros((5, 5), dtype=np.float32)
split = build_cost_graph(island, zeros, zeros.astype(np.uint8), zeros, analysis)
_, split_pred = shortest_from(split, [(2, 0)], island.shape)
assert path_to(split_pred[0], (2, 0), (2, 4), island.shape) == []
assert path_to(split_pred[0], (2, 0), (0, 1), island.shape)[-1] == (0, 1)
roads = np.zeros(heightmap.shape, dtype=bool)
roads[40:60, 40:60] = True
direct = build_cost_graph(*args, road_mask=roads, road_factor=0.1)
assert abs(with_roads(graph, roads, 0.1) - direct).max() < 1e-4
assert abs(with_roads(graph, np.zeros_like(roads), 0.1) - graph).max() == 0
print("cost graph checks passed")
