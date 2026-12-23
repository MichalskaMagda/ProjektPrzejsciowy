"""Terrain analysis: numerical maps derived from a heightmap."""
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from terrain.config import TerrainConfig
from terrain.noise_fields import smoothstep

WATER, FLAT, GENTLE, STEEP, CLIFF = 0, 1, 2, 3, 4
TERRAIN_CLASSES = {
    WATER: "water",
    FLAT: "flat",
    GENTLE: "gentle",
    STEEP: "steep",
    CLIFF: "cliff",
}


@dataclass(frozen=True)
class AnalysisConfig:
    """
    Attributes:
        water_level: threshold (0-1).
        water_fraction: if set, water_level is replaced by the heightmap quantile at this
            fraction (see resolve_water_level); None keeps the absolute water_level.
        water_optimal_dist: distance from water (in cells) at which the water bonus peaks.
        water_bonus_weight: weight of the proximity-to-water bonus in suitability (0-1).
        neighborhood_radius: radius (cells) of the averaging window for city-sized
            patches; window size is 2 * radius + 1 (0 = no averaging).
    """

    water_level: float = 0.05
    water_fraction: float | None = None
    flat_max_slope: float = 5.0
    gentle_max_slope: float = 15.0
    steep_max_slope: float = 30.0
    water_optimal_dist: float = 8.0
    water_bonus_weight: float = 0.2
    neighborhood_radius: int = 2
    elevation_weight: float = 0.25
    slope_weight: float = 0.35
    vegetation_weight: float = 0.25
    water_weight: float = 0.15
    bridge_cost: float = 40.0

    def __post_init__(self):
        if not 0.0 <= self.water_level < 1.0:
            raise ValueError("water_level must be in [0, 1)")
        if self.water_fraction is not None and not 0.0 <= self.water_fraction < 1.0:
            raise ValueError("water_fraction must be in [0, 1) or null")
        if not 0.0 < self.flat_max_slope < self.gentle_max_slope < self.steep_max_slope < 90.0:
            raise ValueError("slope thresholds must satisfy 0 < flat < gentle < steep < 90")
        if self.water_optimal_dist <= 0:
            raise ValueError("water_optimal_dist must be > 0")
        if not 0.0 <= self.water_bonus_weight <= 1.0:
            raise ValueError("water_bonus_weight must be in [0, 1]")
        if self.neighborhood_radius < 0:
            raise ValueError("neighborhood_radius must be >= 0")
        for weight in (
            self.elevation_weight,
            self.slope_weight,
            self.vegetation_weight,
            self.water_weight,
        ):
            if not 0.0 <= weight <= 1.0:
                raise ValueError("city criterion weights must be in [0, 1]")
        if abs(
            self.elevation_weight
            + self.slope_weight
            + self.vegetation_weight
            + self.water_weight
            - 1.0
        ) > 1e-6:
            raise ValueError("city criterion weights must sum to 1")
        if self.bridge_cost < 0:
            raise ValueError("bridge_cost must be >= 0")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_dict(self):
        return asdict(self)


def resolve_water_level(heightmap: np.ndarray, analysis: AnalysisConfig) -> AnalysisConfig:
    """Return analysis with water_level set to the water_fraction quantile of heightmap.

    No-op when water_fraction is None. Call once, right after generating the heightmap,
    so every later stage reads the same absolute water_level.
    """
    if analysis.water_fraction is None:
        return analysis
    return replace(analysis, water_level=float(np.quantile(heightmap, analysis.water_fraction)))


def compute_slope_map(heightmap: np.ndarray, config: TerrainConfig) -> np.ndarray:
    """Return the slope angle in degrees (0 = flat, 90 = vertical).
    """
    spacing = config.world_size / (config.size - 1)
    elevation = heightmap.astype(np.float64) * config.height_scale
    d_row, d_col = np.gradient(elevation, spacing)
    return np.degrees(np.arctan(np.hypot(d_row, d_col))).astype(np.float32)


def classify_terrain(heightmap: np.ndarray, slope_map: np.ndarray, analysis: AnalysisConfig) -> np.ndarray:
    """Return a uint8 map(TERRAIN_CLASSES)."""
    terrain = np.full(heightmap.shape, CLIFF, dtype=np.uint8)
    terrain[slope_map <= analysis.steep_max_slope] = STEEP
    terrain[slope_map <= analysis.gentle_max_slope] = GENTLE
    terrain[slope_map <= analysis.flat_max_slope] = FLAT
    terrain[heightmap < analysis.water_level] = WATER
    return terrain


def compute_buildability_map(heightmap: np.ndarray, slope_map: np.ndarray, analysis: AnalysisConfig) -> np.ndarray:
    """Return a float32 map in [0, 1]: 1 = ideal, 0 = not buildable. (water and steep not buildable)
    """
    score = 1.0 - smoothstep(analysis.flat_max_slope, analysis.gentle_max_slope, slope_map)
    score[heightmap < analysis.water_level] = 0.0
    return score.astype(np.float32)


def analyze_terrain(heightmap: np.ndarray, config: TerrainConfig, analysis: AnalysisConfig) -> dict:
    """Return slope_map, terrain_type_map, buildability_map."""
    slope_map = compute_slope_map(heightmap, config)
    return {
        "slope_map": slope_map,
        "terrain_type_map": classify_terrain(heightmap, slope_map, analysis),
        "buildability_map": compute_buildability_map(heightmap, slope_map, analysis),
    }