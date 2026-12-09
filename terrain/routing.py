import heapq

import numpy as np

_NEIGHBOURS = tuple(
    (dr, dc, float(np.hypot(dr, dc)))
    for dr in (-1, 0, 1)
    for dc in (-1, 0, 1)
    if (dr, dc) != (0, 0)
)


def route_cost(
    from_cell,
    to_cell,
    heightmap,
    slope_map,
    rivers_map,
    vegetation_map,
    analysis,
    config,
    routes_map=None,
):
    dr = to_cell[0] - from_cell[0]
    dc = to_cell[1] - from_cell[1]
    distance = float(np.hypot(dr, dc))
    row, col = to_cell

    if heightmap[row, col] < analysis.water_level:
        return None

    slope_penalty = float(np.clip(slope_map[row, col] / 25.0, 0.0, 3.0))
    vegetation_penalty = float(vegetation_map[row, col])
    terrain_cost = distance * (1.0 + slope_penalty + 1.5 * vegetation_penalty)
    if rivers_map[row, col] > 0:
        terrain_cost *= 5.0
    if routes_map is not None and routes_map[row, col] > 0:
        terrain_cost *= 0.75
    return terrain_cost


def plan_route(
    start,
    goal,
    heightmap,
    slope_map,
    rivers_map,
    vegetation_map,
    analysis,
    config,
    routes_map=None,
):
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return [start], 0.0

    def heuristic(cell):
        return float(np.hypot(goal[0] - cell[0], goal[1] - cell[1]))

    frontier = [(heuristic(start), 0.0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0.0}

    while frontier:
        _, current_cost, current = heapq.heappop(frontier)
        if current_cost != cost_so_far[current]:
            continue
        if current == goal:
            break

        for dr, dc, _ in _NEIGHBOURS:
            neighbour = (current[0] + dr, current[1] + dc)
            if not (0 <= neighbour[0] < heightmap.shape[0]
                    and 0 <= neighbour[1] < heightmap.shape[1]):
                continue
            if neighbour == goal:
                dr = goal[0] - current[0]
                dc = goal[1] - current[1]
                step_cost = float(np.hypot(dr, dc))
            else:
                step_cost = route_cost(
                    current,
                    neighbour,
                    heightmap,
                    slope_map,
                    rivers_map,
                    vegetation_map,
                    analysis,
                    config,
                    routes_map,
                )
                if step_cost is None:
                    continue
            new_cost = cost_so_far[current] + step_cost
            if neighbour not in cost_so_far or new_cost < cost_so_far[neighbour]:
                cost_so_far[neighbour] = new_cost
                came_from[neighbour] = current
                heapq.heappush(
                    frontier,
                    (new_cost + heuristic(neighbour), new_cost, neighbour),
                )

    if goal not in came_from:
        return [], float("inf")

    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path, float(cost_so_far[goal])


def plan_nearest_neighbour_routes(
    sites,
    heightmap,
    slope_map,
    rivers_map,
    vegetation_map,
    analysis,
    config,
):
    if not sites:
        return [], np.zeros(heightmap.shape, dtype=np.uint8)

    remaining = [site for site in sites if site["id"] != start["id"]]
    if not remaining:
        return [], np.zeros(heightmap.shape, dtype=np.uint8)

    start = next(site for site in sites if site["kind"] == "large")
    routes = []
    routes_map = np.zeros(heightmap.shape, dtype=np.uint8)

    while remaining:
        distances = [
            np.hypot(start["row"] - site["row"], start["col"] - site["col"])
            for site in remaining
        ]
        next_site = remaining.pop(int(np.argmin(distances)))
        path, cost = plan_route(
            (start["row"], start["col"]),
            (next_site["row"], next_site["col"]),
            heightmap,
            slope_map,
            rivers_map,
            vegetation_map,
            analysis,
            config,
        )
        if path:
            for row, col in path:
                routes_map[row, col] = 1
            routes.append({
                "from": start["id"],
                "to": next_site["id"],
                "cost": cost,
                "length": len(path),
                "river_crossings": sum(
                    1
                    for row, col in path
                    if rivers_map[row, col] > 0
                ),
                "path": [[row, col] for row, col in path],
            })
        start = next_site

    return routes, routes_map


def plan_pairwise_routes(
    sites,
    heightmap,
    slope_map,
    rivers_map,
    vegetation_map,
    analysis,
    config,
    direct_cost_factor=1.34,
):
    routes_map = np.zeros(heightmap.shape, dtype=np.uint8)
    if len(sites) < 2:
        return [], routes_map

    direct = []
    for i, start in enumerate(sites):
        for goal in sites[i + 1:]:
            path, cost = plan_route(
                (start["row"], start["col"]),
                (goal["row"], goal["col"]),
                heightmap,
                slope_map,
                rivers_map,
                vegetation_map,
                analysis,
                config,
            )
            if path:
                direct.append({
                    "from": start["id"],
                    "to": goal["id"],
                    "cost": cost,
                    "length": len(path),
                    "river_crossings": sum(
                        1 for row, col in path if rivers_map[row, col] > 0
                    ),
                    "path": [[row, col] for row, col in path],
                })

    direct.sort(key=lambda route: route["cost"])
    kept = []
    city_cost = {
        site["id"]: {}
        for site in sites
    }

    for route in direct:
        start_id = route["from"]
        goal_id = route["to"]
        start = next(site for site in sites if site["id"] == start_id)
        goal = next(site for site in sites if site["id"] == goal_id)
        reusable_path, reusable_cost = plan_route(
            (start["row"], start["col"]),
            (goal["row"], goal["col"]),
            heightmap,
            slope_map,
            rivers_map,
            vegetation_map,
            analysis,
            config,
            routes_map,
        )
        if reusable_path:
            route = {
                **route,
                "cost": reusable_cost,
                "length": len(reusable_path),
                "river_crossings": sum(
                    1 for row, col in reusable_path
                    if rivers_map[row, col] > 0
                ),
                "path": [[row, col] for row, col in reusable_path],
            }
        via_cost = float("inf")
        via_city = None
        for site in sites:
            middle_id = site["id"]
            if middle_id in (start_id, goal_id):
                continue
            first = city_cost[start_id].get(middle_id)
            second = city_cost[middle_id].get(goal_id)
            if first is not None and second is not None:
                candidate = first + second
                if candidate < via_cost:
                    via_cost = candidate
                    via_city = middle_id

        if via_cost <= route["cost"] * direct_cost_factor:
            continue

        kept.append({**route, "via": via_city})
        city_cost[start_id][goal_id] = route["cost"]
        city_cost[goal_id][start_id] = route["cost"]
        for row, col in route["path"]:
            routes_map[row, col] = 1
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr = row + dr
                    cc = col + dc
                    if 0 <= rr < heightmap.shape[0] and 0 <= cc < heightmap.shape[1]:
                        routes_map[rr, cc] = 1

    return kept, routes_map
