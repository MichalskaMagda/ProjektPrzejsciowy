import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.cost_graph import build_cost_graph, mst_cost
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.site_model import SiteModelConfig
from terrain.site_sampler import SamplerConfig, prepare_score_maps, sample_layout, sample_layouts
from terrain.suitability import SettlementConfig

analysis = AnalysisConfig.from_json("configs/analysis.json")
model = SiteModelConfig.from_json("configs/site_model.json")
settlements = SettlementConfig()
for bad in ({"levels": 0}, {"sigma_min": 30.0}, {"beta": 0.0}):
    try:
        SamplerConfig(**bad)
    except ValueError:
        continue
    raise AssertionError(f"accepted {bad}")

config = TerrainConfig.from_json("configs/hills.json")
heightmap = generate_heightmap(config)
maps = analyze_terrain(heightmap, config, analysis)
rivers = generate_rivers(heightmap, config, analysis)
score_maps = prepare_score_maps(heightmap, maps["slope_map"], maps["buildability_map"], config, analysis,
                                settlements, model, rivers)
args = (score_maps, heightmap, maps["slope_map"], config, settlements, model)

layouts = sample_layouts(*args, n_samples=8, seed=3)
assert layouts == sample_layouts(*args, n_samples=8, seed=3)
assert layouts != sample_layouts(*args, n_samples=8, seed=4)
spacing = config.world_size / (config.size - 1)
for layout in layouts:
    assert [s["id"] for s in layout] == list(range(len(layout)))
    for s in layout:
        assert s["suitability"] >= model.min_score
        assert score_maps[s["kind"]][0][s["row"], s["col"]] == np.float32(s["suitability"])
        assert s["radius"] <= s["x"] <= config.world_size - s["radius"]
    for i, a in enumerate(layout):
        for b in layout[i + 1:]:
            assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) - a["radius"] - b["radius"] >= settlements.min_gap - 1e-6
full = sum(len(layout) == 4 for layout in layouts)
assert full >= 6, full

_, trajectory = sample_layout(*args, seed=0, return_trajectory=True)
assert trajectory.shape == (SamplerConfig().levels + 1, 4, 2)
first, last = np.abs(np.diff(trajectory[:2], axis=0)).mean(), np.abs(np.diff(trajectory[-2:], axis=0)).mean()
assert first > last
graph = build_cost_graph(heightmap, maps["slope_map"], rivers, np.zeros_like(heightmap), analysis)
assert np.isfinite(mst_cost(layouts[0], graph, heightmap.shape)) and mst_cost(layouts[0][:1], graph, heightmap.shape) == 0.0
print(f"{full}/8 full layouts; mean move first level {first:.1f} cells, last level {last:.2f} cells")
print("site sampler checks passed")
