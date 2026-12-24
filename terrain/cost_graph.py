"""Vectorized 8-neighbour cost graph + scipy Dijkstra.

Edge weight = routing.route_cost without the road-reuse discount (same slope, vegetation and
bridge terms), so one-to-all shortest paths replace many A* calls. Optional road_mask scales
steps between two road cells by road_factor (cheap reuse when building, fast travel when driving).
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

_NEIGHBOURS = tuple(
    (dr, dc, float(np.hypot(dr, dc)))
    for dr in (-1, 0, 1)
    for dc in (-1, 0, 1)
    if (dr, dc) != (0, 0)
)


def _window(offset: int, length: int) -> slice:
    return slice(max(0, offset), length + min(0, offset))


def build_cost_graph(heightmap, slope_map, rivers_map, vegetation_map, analysis,
                     road_mask=None, road_factor: float = 1.0) -> csr_matrix:
    n_rows, n_cols = heightmap.shape
    index = np.arange(heightmap.size).reshape(heightmap.shape)
    land = heightmap >= analysis.water_level
    river = rivers_map > 0
    slope_penalty = np.clip(slope_map / 25.0, 0.0, 3.0)
    sources, targets, weights = [], [], []
    for dr, dc, distance in _NEIGHBOURS:
        src = (_window(-dr, n_rows), _window(-dc, n_cols))
        dst = (_window(dr, n_rows), _window(dc, n_cols))
        cost = distance * (1.0 + slope_penalty[dst]) + distance * 1.5 * vegetation_map[dst]
        cost = cost + analysis.bridge_cost * (river[dst] & ~river[src])
        cost = cost + 20.0 * analysis.bridge_cost * (river[dst] & river[src])
        if road_mask is not None:
            cost = np.where(road_mask[src] & road_mask[dst], cost * road_factor, cost)
        keep = land[dst]
        sources.append(index[src][keep])
        targets.append(index[dst][keep])
        weights.append(np.maximum(cost[keep], 1e-9))
    return csr_matrix(
        (np.concatenate(weights), (np.concatenate(sources), np.concatenate(targets))),
        shape=(heightmap.size, heightmap.size),
    )


def with_roads(graph: csr_matrix, road_mask: np.ndarray, road_factor: float) -> csr_matrix:
    """Copy of graph with steps between two road cells scaled by road_factor (no rebuild)."""
    coo = graph.tocoo()
    road = road_mask.ravel()
    data = np.where(road[coo.row] & road[coo.col], coo.data * road_factor, coo.data)
    return csr_matrix((np.maximum(data, 1e-9), (coo.row, coo.col)), shape=graph.shape)


def shortest_from(graph: csr_matrix, cells, shape):
    """One-to-all costs and predecessors from each (row, col) in cells: arrays (k, N)."""
    indices = [int(row) * shape[1] + int(col) for row, col in cells]
    return dijkstra(graph, directed=True, indices=indices, return_predecessors=True)


def mst_cost(sites: list, graph: csr_matrix, shape) -> float:
    """Cost of the minimum spanning tree over shortest-path costs between sites (inf if disconnected)."""
    if len(sites) < 2:
        return 0.0
    costs, _ = shortest_from(graph, [(s["row"], s["col"]) for s in sites], shape)
    pair = costs[:, [s["row"] * shape[1] + s["col"] for s in sites]]
    pair = np.minimum(pair, pair.T)
    connected, total = {0}, 0.0
    while len(connected) < len(sites):
        best = min((pair[i, j], j) for i in connected for j in range(len(sites)) if j not in connected)
        if not np.isfinite(best[0]):
            return float("inf")
        total += float(best[0])
        connected.add(best[1])
    return total


def path_to(predecessors_row: np.ndarray, source, target, shape) -> list:
    """Cells from source to target (row, col), [] if unreachable."""
    start = int(source[0]) * shape[1] + int(source[1])
    node = int(target[0]) * shape[1] + int(target[1])
    path = [divmod(node, shape[1])]
    while node != start:
        node = int(predecessors_row[node])
        if node < 0:
            return []
        path.append(divmod(node, shape[1]))
    path.reverse()
    return path
