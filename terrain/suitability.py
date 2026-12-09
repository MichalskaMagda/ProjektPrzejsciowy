"""Settlement suitability + greedy city site selection."""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import convolve
from scipy.ndimage import distance_transform_edt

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
    large_count: int = 1
    small_count: int = 3
    min_gap: float = 100.0
    min_suitability: float = 0.8
    growth_weight: float = 0.1
    population_size: int = 20
    generations: int = 12
    mutation_rate: float = 0.15

    def __post_init__(self):
        if not 0.0 < self.small_radius <= self.large_radius:
            raise ValueError("radii must satisfy 0 < small_radius <= large_radius")
        if not isinstance(self.large_count, int) or self.large_count < 0:
            raise ValueError("large_count must be a non-negative integer")
        if not isinstance(self.small_count, int) or self.small_count < 0:
            raise ValueError("small_count must be a non-negative integer")
        if self.min_gap < 0.0:
            raise ValueError("min_gap must be >= 0")
        if not 0.0 <= self.min_suitability <= 1.0:
            raise ValueError("min_suitability must be in [0, 1]")
        if self.growth_weight < 0.0:
            raise ValueError("growth_weight must be >= 0")
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")

    def to_dict(self):
        return asdict(self)


def disc_kernel(radius_samples: int) -> np.ndarray:
    """Disc kernel, sums to 1."""
    axis = np.arange(-radius_samples, radius_samples + 1)
    xx, yy = np.meshgrid(axis, axis)
    kernel = (xx**2 + yy**2 <= radius_samples**2).astype(np.float64)
    return kernel / kernel.sum()


def weighted_site_buildability(
    heightmap,
    slope_map,
    vegetation_map,
    rivers_map,
    buildability,
    analysis,
):
    elevation_score = np.clip(heightmap, 0.0, 1.0)
    slope_score = 1.0 - np.clip(slope_map / 45.0, 0.0, 1.0)
    vegetation_score = 1.0 - np.clip(vegetation_map, 0.0, 1.0)
    water_distance = distance_transform_edt(rivers_map == 0)
    water_score = np.exp(-water_distance / max(analysis.water_optimal_dist, 1.0))

    score = (
        analysis.elevation_weight * elevation_score
        + analysis.slope_weight * slope_score
        + analysis.vegetation_weight * vegetation_score
        + analysis.water_weight * water_score
    )
    score *= buildability
    score[heightmap < analysis.water_level] = 0.0
    score[rivers_map > 0] = 0.0
    return np.clip(score, 0.0, 1.0).astype(np.float32)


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
        ("large", settlements.large_radius, settlements.large_count),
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
        if len(eligible) < count:
            eligible = np.flatnonzero(
                (buildability > 0.0)
                & inside
            )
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


def select_sites_genetic(
    heightmap: np.ndarray,
    slope_map: np.ndarray,
    buildability: np.ndarray,
    config: TerrainConfig,
    settlements: SettlementConfig,
) -> list:
    small_count = settlements.small_count
    target_count = settlements.large_count + small_count
    spacing = config.world_size / (config.size - 1)
    rows, cols = np.indices(heightmap.shape)

    candidates = []
    for row, col in zip(*np.where(buildability > 0.0)):
        x = col * spacing
        y = row * spacing
        if (
            x >= settlements.large_radius
            and x <= config.world_size - settlements.large_radius
            and y >= settlements.large_radius
            and y <= config.world_size - settlements.large_radius
        ):
            candidates.append((int(row), int(col)))
    if len(candidates) < target_count:
        return select_sites(
            heightmap,
            slope_map,
            buildability,
            config,
            settlements,
        )

    scores = np.array([
        buildability[row, col]
        for row, col in candidates
    ], dtype=np.float64)

    def fitness(individual):
        total = float(scores[list(individual)].sum())
        points = [candidates[index] for index in individual]
        for i, (row_a, col_a) in enumerate(points):
            for row_b, col_b in points[i + 1:]:
                distance = np.hypot(row_a - row_b, col_a - col_b) * spacing
                if distance < settlements.min_gap:
                    total -= (settlements.min_gap - distance)
        return total

    rng = np.random.default_rng(config.seed)
    population = []
    for _ in range(settlements.population_size):
        population.append(rng.choice(len(candidates), target_count, replace=False))

    for _ in range(settlements.generations):
        population.sort(key=fitness, reverse=True)
        next_population = population[:2]
        while len(next_population) < settlements.population_size:
            parent_a = population[rng.integers(0, len(population) // 2)]
            parent_b = population[rng.integers(0, len(population) // 2)]
            cross = rng.integers(1, target_count)
            child = np.unique(
                np.concatenate((parent_a[:cross], parent_b[cross:])),
                return_index=False,
            )
            while len(child) < target_count:
                choice = rng.integers(len(candidates))
                if choice not in child:
                    child = np.append(child, choice)
            if rng.random() < settlements.mutation_rate:
                gene = rng.integers(target_count)
                child[gene] = rng.integers(len(candidates))
            if len(set(child.tolist())) == target_count:
                next_population.append(child)
        population = next_population

    best = max(population, key=fitness)
    placed = []
    for index, candidate_index in enumerate(best):
        row, col = candidates[candidate_index]
        kind = "large" if index < settlements.large_count else "small"
        radius = settlements.large_radius if kind == "large" else settlements.small_radius
        placed.append({
            "id": len(placed),
            "kind": kind,
            "row": row,
            "col": col,
            "x": col * spacing,
            "y": row * spacing,
            "radius": radius,
            "elevation": float(heightmap[row, col]) * config.height_scale,
            "slope": float(slope_map[row, col]),
            "suitability": float(buildability[row, col]),
        })
    return placed
