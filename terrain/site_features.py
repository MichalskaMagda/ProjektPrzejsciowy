"""Per-site features: every value describes the whole city disc centred on a cell."""
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, maximum_filter, minimum_filter

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.suitability import disc_kernel

FEATURE_NAMES = (
    "buildability", "unbuildable_share", "water_share", "slope_mean",
    "slope_max", "flood_margin", "water_distance", "growth",
)


def radius_in_samples(radius: float, config: TerrainConfig) -> int:
    return max(1, int(round(radius / (config.world_size / (config.size - 1)))))


def _disc_mean(field: np.ndarray, radius_samples: int) -> np.ndarray:
    return convolve(field.astype(np.float64), disc_kernel(radius_samples), mode="constant", cval=0.0)


def water_mask(heightmap: np.ndarray, analysis: AnalysisConfig, rivers_map=None) -> np.ndarray:
    water = heightmap < analysis.water_level
    if rivers_map is not None:
        water = water | (rivers_map > 0)
    return water


def compute_site_features(heightmap: np.ndarray, slope_map: np.ndarray, buildability: np.ndarray,
                          config: TerrainConfig, analysis: AnalysisConfig, radius: float,
                          rivers_map=None) -> dict:
    """Feature maps for a city of the given radius (world units).

    shares in [0, 1]; slopes in degrees; flood_margin = lowest point of the disc above water
    (world units); water_distance = centre to nearest water (world units, inf if no water).
    """
    spacing = config.world_size / (config.size - 1)
    samples = radius_in_samples(radius, config)
    footprint = disc_kernel(samples) > 0
    water = water_mask(heightmap, analysis, rivers_map)
    unbuildable = water | (slope_map > analysis.gentle_max_slope)
    elevation = heightmap.astype(np.float64) * config.height_scale
    if water.any():
        distance = distance_transform_edt(~water) * spacing
    else:
        distance = np.full(heightmap.shape, np.inf)
    return {
        "buildability": _disc_mean(buildability, samples),
        "unbuildable_share": _disc_mean(unbuildable, samples),
        "water_share": _disc_mean(water, samples),
        "slope_mean": _disc_mean(slope_map, samples),
        "slope_max": maximum_filter(slope_map.astype(np.float64), footprint=footprint, mode="nearest"),
        "flood_margin": minimum_filter(elevation, footprint=footprint, mode="nearest")
        - analysis.water_level * config.height_scale,
        "water_distance": distance,
        "growth": _disc_mean(buildability, 2 * samples),
    }
