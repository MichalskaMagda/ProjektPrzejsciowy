"""Hydrology: river network traced over a heightmap (pure functions, no side effects)."""
import heapq

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig

# 8 neighbours (D8): (d_row, d_col, distance in cells)
_NEIGHBOURS = tuple(
    (dr, dc, float(np.hypot(dr, dc)))
    for dr in (-1, 0, 1)
    for dc in (-1, 0, 1)
    if (dr, dc) != (0, 0)
)
_PEAK_WINDOW = 5  # a source must be the maximum of a 5x5 window (distinct peaks)


def _is_border(cell, shape):
    return cell[0] in (0, shape[0] - 1) or cell[1] in (0, shape[1] - 1)


def select_river_sources(heightmap: np.ndarray, config: TerrainConfig, analysis: AnalysisConfig) -> list:
    if config.river_sources == 0:
        return []
    is_peak = heightmap >= maximum_filter(heightmap, size=_PEAK_WINDOW, mode="nearest")
    is_peak &= heightmap >= analysis.water_level
    is_peak[[0, -1], :] = False
    is_peak[:, [0, -1]] = False
    rows, cols = np.nonzero(is_peak)
    if rows.size == 0:
        return []
    heights = heightmap[rows, cols]
    order = np.argsort(-heights, kind="stable")  # highest first, deterministic
    rows, cols, heights = rows[order], cols[order], heights[order]

    above = int(np.count_nonzero(heights >= config.river_min_height))
    wanted = min(config.river_sources, rows.size)
    rng = np.random.default_rng(config.seed + 1)
    if above >= wanted:
        chosen = np.sort(rng.choice(above, size=wanted, replace=False))
    else:  # fallback: everything above the threshold + the highest of the rest
        chosen = np.arange(wanted)
    return [(int(rows[i]), int(cols[i])) for i in chosen]


def fill_depressions(heightmap: np.ndarray, water_level: float, epsilon: float = 1e-6) -> np.ndarray:
    shape = heightmap.shape
    filled = heightmap.astype(np.float64)
    done = np.zeros(shape, dtype=bool)
    heap = []
    for r in range(shape[0]):
        for c in range(shape[1]):
            if _is_border((r, c), shape) or heightmap[r, c] < water_level:
                done[r, c] = True
                heap.append((filled[r, c], r, c))
    heapq.heapify(heap)
    while heap:
        level, r, c = heapq.heappop(heap)
        for dr, dc, _ in _NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < shape[0] and 0 <= nc < shape[1]) or done[nr, nc]:
                continue
            done[nr, nc] = True
            filled[nr, nc] = max(filled[nr, nc], level + epsilon)
            heapq.heappush(heap, (filled[nr, nc], nr, nc))
    return filled


def trace_river(filled: np.ndarray, heightmap: np.ndarray, source, water_level: float,
                existing: np.ndarray) -> list:
    shape = heightmap.shape
    path = [source]
    cell = source
    while not _is_border(cell, shape) and heightmap[cell] >= water_level:
        if cell != source and existing[cell]:
            break
        best, best_drop = None, 0.0
        for dr, dc, dist in _NEIGHBOURS:
            nb = (cell[0] + dr, cell[1] + dc)
            drop = (filled[cell] - filled[nb]) / dist
            if drop > best_drop:
                best, best_drop = nb, drop
        if best is None:  # cannot happen on a filled surface; guard against infinite loops
            break
        path.append(best)
        cell = best
    return path


def generate_rivers(heightmap: np.ndarray, config: TerrainConfig, analysis: AnalysisConfig) -> np.ndarray:
    mask = np.zeros(heightmap.shape, dtype=bool)
    sources = select_river_sources(heightmap, config, analysis)
    if sources:
        rng = np.random.default_rng(config.seed + 2)
        meander_noise = gaussian_filter(rng.standard_normal(heightmap.shape), sigma=6.0)
        perturbed = heightmap.astype(np.float64) + meander_noise * 2e-4
        filled = fill_depressions(perturbed, analysis.water_level)

        for source in sources:
            rows, cols = zip(*trace_river(filled, heightmap, source, analysis.water_level, mask))
            mask[rows, cols] = True
    if config.river_width > 0:
        mask = binary_dilation(mask, iterations=config.river_width)
    mask &= heightmap >= analysis.water_level
    return mask.astype(np.uint8)