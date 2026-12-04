"""Terrain analysis: numerical maps derived from a heightmap."""
from dataclasses import asdict, dataclass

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
    """Thresholds used to classify terrain and score buildability.

    Attributes:
        water_level: Heightmap values below this are water (0-1 scale).
        flat_max_slope: Slopes up to this angle (degrees) are fully buildable.
        gentle_max_slope: Upper slope limit of the gentle class; buildability reaches 0 here.
        steep_max_slope: Upper slope limit of the steep class; steeper terrain is cliff.
    """

    water_level: float = 0.05
    flat_max_slope: float = 5.0
    gentle_max_slope: float = 15.0
    steep_max_slope: float = 30.0

    def __post_init__(self):
        if not 0.0 <= self.water_level < 1.0:
            raise ValueError("water_level must be in [0, 1)")
        if not 0.0 < self.flat_max_slope < self.gentle_max_slope < self.steep_max_slope < 90.0:
            raise ValueError("slope thresholds must satisfy 0 < flat < gentle < steep < 90")

    def to_dict(self):
        return asdict(self)


def compute_slope_map(heightmap: np.ndarray, config: TerrainConfig) -> np.ndarray:
    """Return the slope angle in degrees (0 = flat, 90 = vertical) for every sample.

    Heights are converted to world units, so the result is independent of the
    resolution. Uses central differences (one-sided at the map border).
    """
    spacing = config.world_size / (config.size - 1)
    elevation = heightmap.astype(np.float64) * config.height_scale
    d_row, d_col = np.gradient(elevation, spacing)
    return np.degrees(np.arctan(np.hypot(d_row, d_col))).astype(np.float32)


def classify_terrain(heightmap: np.ndarray, slope_map: np.ndarray, analysis: AnalysisConfig) -> np.ndarray:
    """Return a uint8 map of terrain classes (see TERRAIN_CLASSES)."""
    terrain = np.full(heightmap.shape, CLIFF, dtype=np.uint8)
    terrain[slope_map <= analysis.steep_max_slope] = STEEP
    terrain[slope_map <= analysis.gentle_max_slope] = GENTLE
    terrain[slope_map <= analysis.flat_max_slope] = FLAT
    terrain[heightmap < analysis.water_level] = WATER
    return terrain


def compute_buildability_map(heightmap: np.ndarray, slope_map: np.ndarray, analysis: AnalysisConfig) -> np.ndarray:
    """Return a float32 map in [0, 1]: 1 = ideal for building, 0 = not buildable.

    Score is 1 up to flat_max_slope and falls smoothly to 0 at gentle_max_slope.
    Water is never buildable.
    """
    score = 1.0 - smoothstep(analysis.flat_max_slope, analysis.gentle_max_slope, slope_map)
    score[heightmap < analysis.water_level] = 0.0
    return score.astype(np.float32)