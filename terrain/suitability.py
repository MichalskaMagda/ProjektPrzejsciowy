"""Settlement suitability + greedy city site selection."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import convolve

from terrain.config import TerrainConfig


@dataclass(frozen=True)
class SettlementConfig:
    """
    - large_radius / small_radius: city radius (world units)
    (parametry do wyboru raczej obecnie na mapie 3 + 1 ale bym chcial moze by wyznaczalo samo tez heurysytka/czesc)
    - small_count: number of small cities
    - min_gap: min distance between city edges
    - min_suitability: min score to accept a site
    - growth_weight: bonus for room around the city (2x radius)
    """

    large_radius: float = 100.0
    small_radius: float = 50.0
    small_count: int = 3
    min_gap: float = 100.0
    min_suitability: float = 0.8
    growth_weight: float = 0.1

    def __post_init__(self):
        if not 0.0 < self.small_radius <= self.large_radius:
            raise ValueError("radii must satisfy 0 < small_radius <= large_radius")
        if not isinstance(self.small_count, int) or self.small_count < 0:
            raise ValueError("small_count must be a non-negative integer")
        if self.min_gap < 0.0:
            raise ValueError("min_gap must be >= 0")
        if not 0.0 <= self.min_suitability <= 1.0:
            raise ValueError("min_suitability must be in [0, 1]")
        if self.growth_weight < 0.0:
            raise ValueError("growth_weight must be >= 0")

    def to_dict(self):
        return asdict(self)


def disc_kernel(radius_samples: int) -> np.ndarray:
    """Disc kernel, sums to 1."""
    axis = np.arange(-radius_samples, radius_samples + 1)
    xx, yy = np.meshgrid(axis, axis)
    kernel = (xx**2 + yy**2 <= radius_samples**2).astype(np.float64)
    return kernel / kernel.sum()


def compute_site_suitability(buildability: np.ndarray, config: TerrainConfig, radius: float) -> np.ndarray:
    """
    - mean buildability in a disc around each point
    - outside the map = 0
    """
    spacing = config.world_size / (config.size - 1)
    radius_samples = max(1, int(round(radius / spacing)))
    result = convolve(
        buildability.astype(np.float64), disc_kernel(radius_samples), mode="constant", cval=0.0
    )
    return result.astype(np.float32)


def _fits_gap(row, col, radius, placed, spacing, min_gap):
    for site in placed:
        distance = np.hypot(row - site["row"], col - site["col"]) * spacing
        if distance - radius - site["radius"] < min_gap:
            return False
    return True


def select_sites(
    heightmap: np.ndarray,
    slope_map: np.ndarray,
    buildability: np.ndarray,
    config: TerrainConfig,
    settlements: SettlementConfig,
) -> list:
    """
    - 1 large city first, then small ones
    - site ok if: score >= min_suitability, inside map, min_gap from others
    - rank = score + growth_weight * score(2x radius)
    - may return fewer sites than requested
    - dict keys: id, kind, row, col, x, y, radius, elevation, slope, suitability
    """
    spacing = config.world_size / (config.size - 1)
    rows, cols = np.indices(heightmap.shape)
    placed = []
    for kind, radius, count in (
        ("large", settlements.large_radius, 1),
        ("small", settlements.small_radius, settlements.small_count),
    ):
        if count == 0:
            continue
        score = compute_site_suitability(buildability, config, radius)
        growth = compute_site_suitability(buildability, config, 2.0 * radius)
        rank = score.astype(np.float64) + settlements.growth_weight * growth
        inside = (
            (cols * spacing >= radius)
            & (cols * spacing <= config.world_size - radius)
            & (rows * spacing >= radius)
            & (rows * spacing <= config.world_size - radius)
        )
        eligible = np.flatnonzero((score >= settlements.min_suitability) & inside)
        order = eligible[np.argsort(-rank.ravel()[eligible], kind="stable")]
        found = 0
        for index in order:
            row, col = divmod(int(index), heightmap.shape[1])
            if not _fits_gap(row, col, radius, placed, spacing, settlements.min_gap):
                continue
            placed.append({
                "id": len(placed),
                "kind": kind,
                "row": row,
                "col": col,
                "x": col * spacing,
                "y": row * spacing,
                "radius": float(radius),
                "elevation": float(heightmap[row, col]) * config.height_scale,
                "slope": float(slope_map[row, col]),
                "suitability": float(score[row, col]),
            })
            found += 1
            if found == count:
                break
    return placed
