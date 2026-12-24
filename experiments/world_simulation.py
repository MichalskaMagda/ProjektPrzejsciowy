"""python experiments/world_simulation.py: start layout (greedy / best-of-16 / median sample) vs simulated world.

5 profiles x 2 seeds, budget 0.5 %, 30 epochs -> output/start_study.json (~10 min).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.cost_graph import build_cost_graph, mst_cost
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.simulation import SimulationConfig, WorldSimulation
from terrain.site_model import SiteModelConfig, select_sites_model
from terrain.site_sampler import prepare_score_maps, sample_layouts
from terrain.suitability import SettlementConfig
from terrain.vegetation import generate_vegetation

ANALYSIS = AnalysisConfig.from_json(ROOT / "configs/analysis.json")
MODEL = SiteModelConfig.from_json(ROOT / "configs/site_model.json")
SETTLEMENTS = SettlementConfig()
DEFAULTS = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
PROFILES = ("flat", "hills", "mountains", "forest", "mixed")
SEEDS = (12345, 12346)
SIM = SimulationConfig(budget_rate=0.005)
OUTPUT = ROOT / "output/start_study.json"


def build_world(profile, seed):
    own = json.loads((ROOT / f"configs/{profile}.json").read_text(encoding="utf-8"))
    config = TerrainConfig(**{**DEFAULTS, **own, "seed": seed})
    heightmap = generate_heightmap(config)
    maps = analyze_terrain(heightmap, config, ANALYSIS)
    maps["rivers_map"] = generate_rivers(heightmap, config, ANALYSIS)
    maps["vegetation_map"] = generate_vegetation(heightmap, maps["slope_map"], maps["rivers_map"], config, ANALYSIS)
    return config, heightmap, maps


def start_layouts(config, heightmap, maps, seed, n_samples=16):
    """{"greedy", "best", "median"}: greedy model sites and the sampled layouts with lowest / median MST cost."""
    graph = build_cost_graph(heightmap, maps["slope_map"], maps["rivers_map"], maps["vegetation_map"], ANALYSIS)
    greedy = select_sites_model(heightmap, maps["slope_map"], maps["buildability_map"], config, ANALYSIS,
                                SETTLEMENTS, MODEL, maps["rivers_map"])
    score_maps = prepare_score_maps(heightmap, maps["slope_map"], maps["buildability_map"], config, ANALYSIS,
                                    SETTLEMENTS, MODEL, maps["rivers_map"])
    full = [layout for layout in sample_layouts(score_maps, heightmap, maps["slope_map"], config, SETTLEMENTS, MODEL,
                                                n_samples=n_samples, seed=seed)
            if len(layout) == len(greedy)]
    order = np.argsort([mst_cost(layout, graph, heightmap.shape) for layout in full])
    layouts = {"greedy": greedy, "best": full[order[0]], "median": full[order[len(order) // 2]]}
    return layouts, {name: mst_cost(sites, graph, heightmap.shape) for name, sites in layouts.items()}


def simulate(sites, config, heightmap, maps, seed, snapshot_epochs=()):
    world = WorldSimulation(sites, heightmap, maps, config, ANALYSIS, SETTLEMENTS, MODEL, SIM, seed)
    history, snapshots = world.run(snapshot_epochs)
    return world, history, snapshots


def main():
    rows, start = [], time.perf_counter()
    for profile in PROFILES:
        for seed in SEEDS:
            config, heightmap, maps = build_world(profile, seed)
            layouts, msts = start_layouts(config, heightmap, maps, seed)
            for name, sites in layouts.items():
                _, history, _ = simulate(sites, config, heightmap, maps, seed)
                rows.append({"profile": profile, "seed": seed, "start": name, "mst": msts[name], **history[-1]})
                print(profile, seed, name, f"mst {msts[name]:.0f} population {history[-1]['population']:.0f}",
                      flush=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({"sim": SIM.to_dict(), "rows": rows}, indent=1), encoding="utf-8")
    print(f"{len(rows)} runs, {time.perf_counter() - start:.0f} s -> {OUTPUT}")


if __name__ == "__main__":
    main()
