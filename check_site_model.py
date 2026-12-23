import json

import numpy as np

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.site_features import compute_site_features
from terrain.site_model import SiteModelConfig, select_sites_model, site_violations
from terrain.suitability import SettlementConfig

analysis = AnalysisConfig.from_json("configs/analysis.json")
model = SiteModelConfig.from_json("configs/site_model.json")
settlements = SettlementConfig()
defaults = json.loads(open("configs/default.json", encoding="utf-8").read())

assert SiteModelConfig() == model
for bad in ({"max_slope": 0.0}, {"min_score": 1.0}, {"water_scale": 0.0}):
    try:
        SiteModelConfig(**bad)
    except ValueError:
        continue
    raise AssertionError(f"accepted {bad}")

base = TerrainConfig()
flat_height = np.full((base.size, base.size), 0.5, dtype=np.float32)
flat_maps = analyze_terrain(flat_height, base, analysis)
uniform = select_sites_model(flat_height, flat_maps["slope_map"], flat_maps["buildability_map"], base, analysis,
                             settlements, model)
assert len(uniform) == 1 + settlements.small_count
low = np.full_like(flat_height, analysis.water_level + 0.5 / base.height_scale)
low_maps = analyze_terrain(low, base, analysis)
assert select_sites_model(low, low_maps["slope_map"], low_maps["buildability_map"], base, analysis,
                          settlements, model) == []
print("uniform map:", len(uniform), "sites; map 0.5 unit above water:", 0, "sites")

print(f"{'profile':<11}{'seed':>6}{'sites':>6}{'min score':>10}{'min flood':>10}{'max slope':>10}")
for name in ("flat", "hills", "mountains", "forest", "mixed"):
    own = json.loads(open(f"configs/{name}.json", encoding="utf-8").read())
    for seed in (12345,):
        config = TerrainConfig(**{**defaults, **own, "seed": seed})
        heightmap = generate_heightmap(config)
        maps = analyze_terrain(heightmap, config, analysis)
        rivers = generate_rivers(heightmap, config, analysis)
        args = (heightmap, maps["slope_map"], maps["buildability_map"], config, analysis, settlements, model, rivers)
        sites = select_sites_model(*args)
        assert sites == select_sites_model(*args)
        assert [s["id"] for s in sites] == list(range(len(sites)))
        features = {
            r: compute_site_features(heightmap, maps["slope_map"], maps["buildability_map"], config, analysis, r, rivers)
            for r in (settlements.large_radius, settlements.small_radius)
        }
        for s in sites:
            assert site_violations(s, features[s["radius"]], model) == []
            assert s["suitability"] >= model.min_score
            assert s["radius"] <= s["x"] <= config.world_size - s["radius"]
        for i, a in enumerate(sites):
            for b in sites[i + 1:]:
                assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) - a["radius"] - b["radius"] >= settlements.min_gap - 1e-6
        print(
            f"{name:<11}{seed:>6}{len(sites):>6}{min(s['suitability'] for s in sites):>10.3f}"
            f"{min(s['features']['flood_margin'] for s in sites):>10.1f}"
            f"{max(s['features']['slope_max'] for s in sites):>10.1f}"
        )
print("\nsite model checks passed")
