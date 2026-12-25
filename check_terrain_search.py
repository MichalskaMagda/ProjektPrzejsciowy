import json
import time

import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.cmaes import CMAES
from terrain.config import TerrainConfig
from terrain.terrain_search import BOUNDS, at_size, decode, encode, loss, search, terrain_stats

optimum = np.array([0.2, 0.7, 0.4, 0.9])
scales = np.array([1.0, 10.0, 100.0, 3.0])
es = CMAES(np.full(4, 0.5), sigma0=0.3, seed=0)
for _ in range(150):
    batch = es.ask()
    assert batch.min() >= 0 and batch.max() <= 1
    es.tell(((batch - optimum) ** 2 * scales).sum(axis=1))
assert np.abs(es.mean - optimum).max() < 1e-4, es.mean
print(f"CMA-ES on an ill-conditioned quadratic: mean error {np.abs(es.mean - optimum).max():.1e}")

base = TerrainConfig.from_json("configs/default.json")
assert np.allclose(encode(decode(encode(base), base)), encode(base))
for x in np.random.default_rng(0).random((50, len(BOUNDS))):
    config = decode(x, base)
    assert config.base_amplitude + config.mountain_height <= 1 + 1e-9
small = at_size(base, 128)
assert np.isclose(small.world_size / (small.size - 1), base.world_size / (base.size - 1))

analysis = AnalysisConfig.from_json("configs/analysis.json")
stats = terrain_stats(small, analysis)
assert stats.shape == (5,) and np.isclose(stats.sum(), 100.0)

target = [3, 15, 35, 30, 17]
start = time.perf_counter()
found, history = search(target, base, analysis, size=64, evaluations=60)
_, again = search(target, base, analysis, size=64, evaluations=60)
assert [h["loss"] for h in history] == [h["loss"] for h in again], "search must be deterministic"
best = [h["best_loss"] for h in history]
assert all(a >= b for a, b in zip(best, best[1:]))
assert best[-1] < 0.7 * history[0]["loss"], (history[0]["loss"], best[-1])
assert np.isclose(loss(at_size(found, 64), analysis, target, (1, 2)), best[-1])
print(f"size 64 search: loss {history[0]['loss']:.2f} -> {best[-1]:.2f} pp in 60 evaluations, "
      f"{time.perf_counter() - start:.1f} s for two runs")
print(json.dumps({name: round(getattr(found, name), 3) for name in BOUNDS}))
print("check_terrain_search: ok")
