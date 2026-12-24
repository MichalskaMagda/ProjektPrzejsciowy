import tempfile
import time
from pathlib import Path
from dataclasses import replace

import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.sim_render import render_gif
from terrain.simulation import METRICS, SimulationConfig, WorldSimulation, gini
from terrain.site_model import SiteModelConfig, select_sites_model
from terrain.suitability import SettlementConfig
from terrain.vegetation import generate_vegetation

assert gini([1, 1, 1]) == 0.0
assert np.isclose(gini([0, 0, 0, 1]), 0.75)

analysis = AnalysisConfig.from_json("configs/analysis.json")
model = SiteModelConfig.from_json("configs/site_model.json")
settlements = SettlementConfig()
config = replace(TerrainConfig.from_json("configs/mountains.json"), size=128)
heightmap = generate_heightmap(config)
maps = analyze_terrain(heightmap, config, analysis)
maps["rivers_map"] = generate_rivers(heightmap, config, analysis)
maps["vegetation_map"] = generate_vegetation(heightmap, maps["slope_map"], maps["rivers_map"], config, analysis)
sites = select_sites_model(heightmap, maps["slope_map"], maps["buildability_map"], config, analysis, settlements,
                           model, maps["rivers_map"])
sim_config = SimulationConfig(epochs=20)


def run(seed, sim=sim_config):
    world = WorldSimulation(sites, heightmap, maps, config, analysis, settlements, model, sim, seed)
    history, _ = world.run()
    return world, history


start = time.perf_counter()
world, history = run(0)
elapsed = time.perf_counter() - start
_, again = run(0)
assert history == again, "same seed must give the same history"
assert len(history) == sim_config.epochs + 1 and set(history[0]) == set(METRICS)

spacing = config.world_size / (config.size - 1)
cities = world.cities
assert len(cities) >= len(sites)
for i, a in enumerate(cities):
    assert a["population"] > 0
    assert world.found_score[a["row"], a["col"]] >= model.min_score or a["founded"] == 0
    for b in cities[i + 1:]:
        gap = np.hypot(a["row"] - b["row"], a["col"] - b["col"]) * spacing - a["radius"] - b["radius"]
        assert gap >= settlements.min_gap - 1e-9, (a["id"], b["id"], gap)
assert not (world.roads & (heightmap < analysis.water_level)).any(), "roads only on land"
for m in history:
    assert 0.0 <= m["served_share"] <= 1.0 + 1e-9 and 0.0 <= m["gini"] < 1.0
budget = sum(sim_config.budget_rate * h["population"] for h in history[1:])
assert history[-1]["spent"] <= budget + 1e-6
assert history[-1]["road_length"] > 0 and history[-1]["served_share"] > history[0]["served_share"]

flow = world.traffic()
assert flow.min() >= 0 and flow.max() > 0
assert not (flow > 0)[heightmap < analysis.water_level].any(), "traffic only on land"
assert all(0.0 <= m["road_traffic_share"] <= 1.0 + 1e-9 for m in history)
assert history[-1]["road_traffic_share"] > 0.9, history[-1]["road_traffic_share"]

small = WorldSimulation(sites, heightmap, maps, config, analysis, settlements, model, replace(sim_config, epochs=3), 0)
small_history, snapshots = small.run("all")
assert sorted(snapshots) == [0, 1, 2, 3]
with tempfile.TemporaryDirectory() as folder:
    gif = render_gif(Path(folder) / "sim.gif", snapshots, small_history, heightmap, maps, config)
    assert gif.stat().st_size > 10_000

_, poor = run(0, replace(sim_config, budget_rate=0.0))
assert poor[-1]["road_length"] == 0 and poor[-1]["spent"] == 0

print(f"{len(sites)} -> {len(cities)} cities, population {history[0]['population']:.0f} -> "
      f"{history[-1]['population']:.0f}, roads {history[-1]['road_length']:.0f}, "
      f"served {history[-1]['served_share']:.2f}, {elapsed:.1f} s per run")
print("check_simulation: ok")
