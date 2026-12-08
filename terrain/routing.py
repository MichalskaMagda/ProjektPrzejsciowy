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
):
    dr = to_cell[0] - from_cell[0]
    dc = to_cell[1] - from_cell[1]
    distance = float(np.hypot(dr, dc))
    row, col = to_cell

    if heightmap[row, col] < analysis.water_level or rivers_map[row, col] > 0:
        return None

    slope_penalty = float(np.clip(slope_map[row, col] / 45.0, 0.0, 3.0))
    vegetation_penalty = float(vegetation_map[row, col])
    return distance * (1.0 + slope_penalty + 1.5 * vegetation_penalty)


def plan_route(
    start,
    goal,
    heightmap,
    slope_map,
    rivers_map,
    vegetation_map,
    analysis,
    config,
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

    remaining = [site for site in sites if site["kind"] == "small"]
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
                "path": [[row, col] for row, col in path],
            })
        start = next_site

    return routes, routes_map
