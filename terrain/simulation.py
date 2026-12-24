"""World simulation: city growth, founding and road building over epochs.

Heuristic agent-style model (logistic growth, gravity demand, softmax founding), not trained AI.
Every epoch: (1) cities grow logistically towards a capacity raised by accessibility
sum_j P_j exp(-travel_ij / access_scale); (2) maybe a new small city is founded at a site-model-valid
cell, sampled by softmax over logit(score) minus distance to the network; (3) roads are built
from a budget (share of population, savings carry over) by demand x travel saved / build cost.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt

from terrain.cost_graph import build_cost_graph, path_to, shortest_from, with_roads
from terrain.site_features import radius_in_samples
from terrain.site_model import site_score_map
from terrain.suitability import disc_kernel

METRICS = ("epoch", "cities", "population", "gini", "road_length", "spent", "bridges", "forest_road",
           "served_share", "access_mean", "road_traffic_share")


@dataclass(frozen=True)
class SimulationConfig:
    epochs: int = 30
    growth_rate: float = 0.25
    density: float = 0.05
    access_gain: float = 1.0
    access_scale: float = 60.0
    initial_fill: float = 0.5
    new_city_fill: float = 0.1
    found_prob: float = 0.5
    found_beta: float = 1.0
    found_scale: float = 100.0
    travel_factor: float = 0.2
    reuse_factor: float = 0.05
    budget_rate: float = 0.02
    gravity_beta: float = 1.0
    serve_ratio: float = 1.5
    max_roads_per_epoch: int = 3

    def __post_init__(self):
        if self.epochs < 1 or self.max_roads_per_epoch < 0:
            raise ValueError("epochs must be >= 1 and max_roads_per_epoch >= 0")
        if not 0.0 < self.travel_factor <= 1.0 or not 0.0 < self.reuse_factor <= 1.0:
            raise ValueError("travel_factor and reuse_factor must be in (0, 1]")
        if not 0.0 <= self.found_prob <= 1.0:
            raise ValueError("found_prob must be in [0, 1]")
        if min(self.access_scale, self.found_scale, self.density) <= 0:
            raise ValueError("access_scale, found_scale and density must be > 0")

    def to_dict(self):
        return asdict(self)


def gini(values) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) < 2 or values.sum() == 0:
        return 0.0
    ranks = np.arange(1, len(values) + 1)
    return float((2 * ranks - len(values) - 1) @ values / (len(values) * values.sum()))


def _base_capacity(row, col, radius, buildability, config, density):
    samples = radius_in_samples(2 * radius, config)
    kernel = disc_kernel(samples) > 0
    r0, c0 = row - samples, col - samples
    rs, cs = slice(max(r0, 0), row + samples + 1), slice(max(c0, 0), col + samples + 1)
    window = buildability[rs, cs]
    k = kernel[rs.start - r0: rs.start - r0 + window.shape[0], cs.start - c0: cs.start - c0 + window.shape[1]]
    spacing = config.world_size / (config.size - 1)
    return float((window * k).sum() * spacing ** 2 * density)


def _pair_matrix(costs, cities, shape):
    cells = [c["row"] * shape[1] + c["col"] for c in cities]
    pair = costs[:, cells]
    return np.minimum(pair, pair.T)


def _gravity(cities, spacing, beta):
    pop = np.array([c["population"] for c in cities])
    rows = np.array([c["row"] for c in cities], dtype=float)
    cols = np.array([c["col"] for c in cities], dtype=float)
    distance = np.maximum(np.hypot(rows[:, None] - rows, cols[:, None] - cols) * spacing, 1e-9)
    demand = np.outer(pop, pop) / distance ** beta
    np.fill_diagonal(demand, 0.0)
    return demand


class WorldSimulation:
    def __init__(self, sites, heightmap, maps, config, analysis, settlements, model,
                 sim: SimulationConfig = SimulationConfig(), seed: int = 0):
        self.heightmap, self.maps, self.config, self.analysis = heightmap, maps, config, analysis
        self.settlements, self.model, self.sim = settlements, model, sim
        self.rng = np.random.default_rng(seed)
        self.shape = heightmap.shape
        self.spacing = config.world_size / (config.size - 1)
        self.base = build_cost_graph(heightmap, maps["slope_map"], maps["rivers_map"], maps["vegetation_map"], analysis)
        self.found_score, _, _ = site_score_map(heightmap, maps["slope_map"], maps["buildability_map"], config,
                                                analysis, model, settlements.small_radius, maps["rivers_map"])
        self.roads = np.zeros(self.shape, dtype=bool)
        self.savings, self.spent, self.epoch, self.version = 0.0, 0.0, 0, 0
        self.cities, self._direct_rows, self._direct_preds, self._cache = [], [], [], {}
        for site in sites:
            self._add_city(site["row"], site["col"], site["radius"], site["kind"], sim.initial_fill)
        self.history = [self.metrics()]

    def _cells(self):
        return [(c["row"], c["col"]) for c in self.cities]

    def _flat(self):
        return [c["row"] * self.shape[1] + c["col"] for c in self.cities]

    def _add_city(self, row, col, radius, kind, fill):
        capacity = _base_capacity(row, col, radius, self.maps["buildability_map"], self.config, self.sim.density)
        self.cities.append({"id": len(self.cities), "kind": kind, "row": int(row), "col": int(col),
                            "x": col * self.spacing, "y": row * self.spacing, "radius": float(radius),
                            "base_capacity": capacity, "population": fill * capacity, "founded": self.epoch})
        costs, pred = shortest_from(self.base, [(row, col)], self.shape)
        self._direct_rows.append(costs[0])
        self._direct_preds.append(pred[0])
        self.version += 1

    def _cached(self, key, compute, stamp=None):
        stamp = (self.version, stamp)
        if self._cache.get(key, (None,))[0] != stamp:
            self._cache[key] = (stamp, compute())
        return self._cache[key][1]

    def _direct(self):
        return self._cached("direct", lambda: _pair_matrix(np.array(self._direct_rows), self.cities, self.shape))

    def _travel_search(self):
        def compute():
            graph = with_roads(self.base, self.roads, self.sim.travel_factor)
            costs, pred = shortest_from(graph, self._cells(), self.shape)
            return _pair_matrix(costs, self.cities, self.shape), pred
        return self._cached("travel", compute)

    def _travel(self):
        return self._travel_search()[0]

    def traffic(self):
        """Gravity demand assigned to the fastest path of every city pair (all-or-nothing), per cell."""
        return self._cached("traffic", self._assign_traffic, self.epoch)

    def _assign_traffic(self):
        travel, pred = self._travel_search()
        demand = _gravity(self.cities, self.spacing, self.sim.gravity_beta)
        flow = np.zeros(self.shape)
        cells = self._cells()
        for i, j in zip(*np.nonzero(np.triu(np.isfinite(travel), 1))):
            path = path_to(pred[i], cells[i], cells[j], self.shape)
            if path:
                rows, cols = np.array(path).T
                flow[rows, cols] += demand[i, j]
        return flow

    def _build_graph(self):
        return self._cached("build_graph", lambda: with_roads(self.base, self.roads, self.sim.reuse_factor))

    def _build_costs(self):
        return self._cached("build", lambda: shortest_from(self._build_graph(), self._cells(), self.shape))

    def _access(self, travel):
        pop = np.array([c["population"] for c in self.cities])
        weights = np.exp(-travel / self.sim.access_scale)
        np.fill_diagonal(weights, 0.0)
        return weights @ pop

    def _grow(self, access):
        reference = max(access.max(), 1e-9)
        for city, a in zip(self.cities, access):
            capacity = city["base_capacity"] * (1.0 + self.sim.access_gain * a / reference)
            city["population"] += self.sim.growth_rate * city["population"] * (1.0 - city["population"] / capacity)

    def _found(self):
        if self.rng.random() >= self.sim.found_prob:
            return
        radius = self.settlements.small_radius
        rows, cols = np.indices(self.shape)
        ok = (self.found_score >= self.model.min_score)
        ok &= (cols * self.spacing >= radius) & (cols * self.spacing <= self.config.world_size - radius)
        ok &= (rows * self.spacing >= radius) & (rows * self.spacing <= self.config.world_size - radius)
        network = self.roads.copy()
        for city in self.cities:
            gap = np.hypot(rows - city["row"], cols - city["col"]) * self.spacing - radius - city["radius"]
            ok &= gap >= self.settlements.min_gap
            network[city["row"], city["col"]] = True
        candidates = np.flatnonzero(ok)
        if len(candidates) == 0:
            return
        distance = distance_transform_edt(~network).ravel()[candidates] * self.spacing
        score = np.clip(self.found_score.ravel()[candidates], 1e-6, 1 - 1e-6)
        logits = self.sim.found_beta * np.log(score / (1 - score)) - distance / self.sim.found_scale
        p = np.exp(logits - logits.max())
        index = int(self.rng.choice(candidates, p=p / p.sum()))
        self._add_city(*divmod(index, self.shape[1]), radius, "small", self.sim.new_city_fill)

    def _path_cost(self, path, graph):
        cells = np.array([row * self.shape[1] + col for row, col in path])
        return float(np.asarray(graph[cells[:-1], cells[1:]]).sum())

    def _best_road(self):
        travel, direct = self._travel(), self._direct()
        _, pred = self._build_costs()
        graph = self._build_graph()
        target = self.sim.travel_factor * direct
        demand = _gravity(self.cities, self.spacing, self.sim.gravity_beta)
        cells = self._cells()
        best = None
        for i, j in zip(*np.nonzero(np.triu(travel > self.sim.serve_ratio * target, 1) & np.isfinite(direct))):
            for row in (pred[i], self._direct_preds[i]):
                path = path_to(row, cells[i], cells[j], self.shape)
                if len(path) < 2:
                    continue
                saved = travel[i, j] - self.sim.travel_factor * self._path_cost(path, self.base)
                cost = self._path_cost(path, graph)
                if saved > 0.1 * travel[i, j] and cost > 0:
                    value = demand[i, j] * saved / cost
                    if best is None or value > best[0]:
                        best = (value, cost, path)
        return best

    def _build_roads(self):
        self.savings += self.sim.budget_rate * sum(c["population"] for c in self.cities)
        for _ in range(self.sim.max_roads_per_epoch):
            best = self._best_road()
            if best is None or best[1] > self.savings:
                return
            _, cost, path = best
            for row, col in path:
                self.roads[row, col] = True
            self.savings -= cost
            self.spent += cost
            self.version += 1

    def step(self):
        self.epoch += 1
        self._grow(self._access(self._travel()))
        self._found()
        self._build_roads()
        self.history.append(self.metrics())

    def run(self, snapshot_epochs=()):
        """snapshot_epochs: iterable of epochs or "all"."""
        if snapshot_epochs == "all":
            snapshot_epochs = range(self.sim.epochs + 1)
        snapshots = {0: self.snapshot()} if 0 in snapshot_epochs else {}
        for _ in range(self.sim.epochs):
            self.step()
            if self.epoch in snapshot_epochs:
                snapshots[self.epoch] = self.snapshot()
        return self.history, snapshots

    def snapshot(self):
        return {"epoch": self.epoch, "cities": [dict(c) for c in self.cities], "roads": self.roads.copy(),
                "traffic": self.traffic()}

    def metrics(self):
        pop = [c["population"] for c in self.cities]
        travel = self._travel()
        demand = _gravity(self.cities, self.spacing, self.sim.gravity_beta)
        served = travel <= self.sim.serve_ratio * self.sim.travel_factor * self._direct()
        return {
            "epoch": self.epoch,
            "cities": len(self.cities),
            "population": float(sum(pop)),
            "gini": gini(pop),
            "road_length": float(self.roads.sum() * self.spacing),
            "spent": self.spent,
            "bridges": int((self.roads & (self.maps["rivers_map"] > 0)).sum()),
            "forest_road": float(self.maps["vegetation_map"][self.roads].sum() * self.spacing),
            "served_share": float((demand * served).sum() / demand.sum()) if demand.sum() else 1.0,
            "access_mean": float(self._access(travel).mean()),
            "road_traffic_share": self._road_traffic_share(),
        }

    def _road_traffic_share(self):
        flow = self.traffic()
        return float(flow[self.roads].sum() / flow.sum()) if flow.sum() else 0.0
