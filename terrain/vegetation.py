import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.noise_fields import fractal, normalize, smoothstep

_OFFSET_RANGE = 10000.0
_OCTAVES = 3
_DENSITY_SOFTNESS = 0.15      # width of the smoothstep transition around the density threshold
_SLOPE_FADE_START = 20.0      # degrees: vegetation starts to thin out above this slope
_TREELINE = 0.75              # heightmap value above which nothing grows
_TREELINE_FADE = 0.10         # vegetation thins out over this range below the treeline


def vegetation_noise_mask(config: TerrainConfig) -> np.ndarray:
    shape = (config.size, config.size)
    if config.vegetation_density <= 0.0:
        return np.zeros(shape, dtype=np.float32)
    if config.vegetation_density >= 1.0:
        return np.ones(shape, dtype=np.float32)
    offset = np.random.default_rng(config.seed + 2).uniform(0.0, _OFFSET_RANGE, size=2)
    field = normalize(fractal(config.size, offset, config.vegetation_scale, octaves=_OCTAVES))
    threshold = np.quantile(field, 1.0 - config.vegetation_density)
    return smoothstep(
        threshold - _DENSITY_SOFTNESS, threshold + _DENSITY_SOFTNESS, field
    ).astype(np.float32)


def generate_vegetation(heightmap: np.ndarray, slope_map: np.ndarray, rivers_map: np.ndarray,
                        config: TerrainConfig, analysis: AnalysisConfig) -> np.ndarray:
    vegetation = vegetation_noise_mask(config).astype(np.float64)

    fade_start = min(_SLOPE_FADE_START, 2.0 / 3.0 * config.vegetation_max_slope)
    vegetation *= 1.0 - smoothstep(fade_start, config.vegetation_max_slope, slope_map)
    vegetation *= 1.0 - smoothstep(_TREELINE - _TREELINE_FADE, _TREELINE, heightmap)

    vegetation[slope_map > config.vegetation_max_slope] = 0.0
    vegetation[heightmap >= _TREELINE] = 0.0
    vegetation[heightmap < analysis.water_level] = 0.0
    vegetation[rivers_map > 0] = 0.0
    return np.clip(vegetation, 0.0, 1.0).astype(np.float32)