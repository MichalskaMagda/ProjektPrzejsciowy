"""Economics of road networks: gravity-model demand between cities vs network cost.

Heuristic (gravity model from transport economics), not AI. Uses plan_route from
terrain/routing.py without changing it; routes follow the same dict contract.
"""
import heapq

import numpy as np

from terrain.routing import plan_route


def population(site: dict) -> float:
    """Proxy: city area, radius squared (world units)."""
    return float(site["radius"]) ** 2


def gravity_demand(sites: list, beta: float = 1.0) -> dict:
    """{(id_a, id_b): P_a * P_b / distance^beta} for every pair, distance in world units."""
    demand = {}
    for i, a in enumerate(sites):
        for b in sites[i + 1:]:
            distance = max(float(np.hypot(a["x"] - b["x"], a["y"] - b["y"])), 1e-9)
            demand[(a["id"], b["id"])] = population(a) * population(b) / distance ** beta
    return demand


def network_costs(sites: list, routes: list) -> dict:
    """Cheapest cost between every pair of cities over the given routes (inf if not connected)."""
    graph = {site["id"]: [] for site in sites}
    for route in routes:
        graph[route["from"]].append((route["to"], route["cost"]))
        graph[route["to"]].append((route["from"], route["cost"]))
    costs = {}
    for source in graph:
        best = {source: 0.0}
        heap = [(0.0, source)]
        while heap:
            cost, node = heapq.heappop(heap)
            if cost > best[node]:
                continue
            for neighbour, step in graph[node]:
                if cost + step < best.get(neighbour, float("inf")):
                    best[neighbour] = cost + step
                    heapq.heappush(heap, (cost + step, neighbour))
        for target in graph:
            costs[(source, target)] = best.get(target, float("inf"))
    return costs


def evaluate_network(sites: list, routes: list, beta: float = 1.0) -> dict:
    """served_share: demand between connected cities / all demand.
    cost_ratio: demand-weighted (network cost / straight distance in cells), 1 = straight flat roads.
    network_cost: sum of route costs (what is built)."""
    demand = gravity_demand(sites, beta)
    costs = network_costs(sites, routes)
    by_id = {site["id"]: site for site in sites}
    total = sum(demand.values())
    served, weighted = 0.0, 0.0
    for (a, b), value in demand.items():
        cost = costs[(a, b)]
        if np.isfinite(cost):
            straight = max(float(np.hypot(by_id[a]["row"] - by_id[b]["row"], by_id[a]["col"] - by_id[b]["col"])), 1e-9)
            served += value
            weighted += value * cost / straight
    return {
        "routes": len(routes),
        "network_cost": float(sum(route["cost"] for route in routes)),
        "served_share": served / total if total else 1.0,
        "cost_ratio": weighted / served if served else float("inf"),
    }


def plan_gravity_routes(sites, heightmap, slope_map, rivers_map, vegetation_map, analysis, config,
                        beta: float = 1.0, max_ratio: float = 2.0):
    """Demand-driven network: pairs in order of gravity demand; a direct road is built when the
    current network cannot connect the pair at <= max_ratio x the direct A* cost.
    Returns (routes, routes_map) like the planners in terrain/routing.py."""
    routes_map = np.zeros(heightmap.shape, dtype=np.uint8)
    if len(sites) < 2:
        return [], routes_map
    by_id = {site["id"]: site for site in sites}
    demand = gravity_demand(sites, beta)
    kept = []
    for (a, b), _ in sorted(demand.items(), key=lambda item: -item[1]):
        start, goal = by_id[a], by_id[b]
        path, cost = plan_route(
            (start["row"], start["col"]), (goal["row"], goal["col"]),
            heightmap, slope_map, rivers_map, vegetation_map, analysis, config,
        )
        if not path:
            continue
        if network_costs(sites, kept)[(a, b)] <= max_ratio * cost:
            continue
        kept.append({
            "from": a,
            "to": b,
            "cost": cost,
            "length": len(path),
            "river_crossings": sum(1 for row, col in path if rivers_map[row, col] > 0),
            "path": [[row, col] for row, col in path],
        })
        for row, col in path:
            routes_map[row, col] = 1
    return kept, routes_map
