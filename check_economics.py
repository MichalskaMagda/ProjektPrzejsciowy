import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.economics import evaluate_network, gravity_demand, network_costs, plan_gravity_routes


def site(site_id, kind, row, col, spacing):
    return {"id": site_id, "kind": kind, "row": row, "col": col, "x": col * spacing, "y": row * spacing,
            "radius": 100.0 if kind == "large" else 50.0, "suitability": 1.0}


config = TerrainConfig(size=41, world_size=400.0)
analysis = AnalysisConfig()
spacing = config.world_size / (config.size - 1)
sites = [site(0, "large", 20, 5, spacing), site(1, "small", 20, 20, spacing), site(2, "small", 20, 35, spacing)]

demand = gravity_demand(sites)
assert set(demand) == {(0, 1), (0, 2), (1, 2)}
assert demand[(0, 1)] > demand[(1, 2)] > 0
assert np.isclose(demand[(0, 1)], 2 * demand[(0, 2)])

chain = [{"from": 0, "to": 1, "cost": 15.0}, {"from": 1, "to": 2, "cost": 15.0}]
costs = network_costs(sites, chain)
assert costs[(0, 2)] == 30.0 and costs[(2, 0)] == 30.0
assert np.isclose(evaluate_network(sites, chain)["served_share"], 1.0)
assert np.isclose(evaluate_network(sites, chain)["cost_ratio"], 1.0)
partial = evaluate_network(sites, chain[:1])
assert 0.0 < partial["served_share"] < 1.0
assert evaluate_network(sites, [])["served_share"] == 0.0

heightmap = np.full((config.size, config.size), 0.5, dtype=np.float32)
zeros_f = np.zeros_like(heightmap)
zeros_u = np.zeros(heightmap.shape, dtype=np.uint8)
routes, routes_map = plan_gravity_routes(sites, heightmap, zeros_f, zeros_u, zeros_f, analysis, config)
assert [(r["from"], r["to"]) for r in routes] == [(0, 1), (0, 2), (1, 2)]
assert routes_map.dtype == np.uint8 and routes_map.sum() == 31
sparse, _ = plan_gravity_routes(sites, heightmap, zeros_f, zeros_u, zeros_f, analysis, config, max_ratio=3.0)
assert [(r["from"], r["to"]) for r in sparse] == [(0, 1), (0, 2)]
assert evaluate_network(sites, sparse)["served_share"] == evaluate_network(sites, routes)["served_share"]
print("collinear cities: 3 roads at max_ratio 2.0, 2 at 3.0 (network graph ignores that road 0-2 passes city 1)")
print("economics checks passed")
