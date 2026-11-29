import numpy as np
from noise import pnoise2

from terrain.config import TerrainConfig
from terrain.noise_fields import fractal, normalize, ridged, smoothstep
_OFFSET_RANGE = 10000.0 

def generate_heightmap(config: TerrainConfig) -> np.ndarray:
    """ returns a normalized [0, 1] heightmap of shape (size, size) with values in [0, 1];
    gets its parameters from config (terrain.config.TerrainConfig). Row index is the Y axis, column index is the X axis.

    # obecnie offset jest losowy, ale mozna go ustalic zeby generowac powtarzalne mapy przy tym samym seedzie
    """
    offsets = np.random.default_rng(config.seed).uniform(0.0, _OFFSET_RANGE, size=(3, 2))
    base = normalize(
        fractal(
            config.size, offsets[0], config.scale,
            config.octaves, config.persistence, config.lacunarity,
        )
    )
    heightmap = config.base_amplitude * base

    if config.mountain_height > 0.0 and config.mountain_coverage > 0.0:
        ridges = normalize(
            fractal(config.size, offsets[1], config.mountain_scale, transform=ridged)
        )
        mask = mountain_mask(config, offsets[2])
        heightmap = heightmap + config.mountain_height * mask * ridges

    return np.clip(heightmap, 0.0, 1.0).astype(np.float32)



def _normalize(heightmap: np.ndarray) -> np.ndarray:
    low = float(heightmap.min())
    high = float(heightmap.max())
    if high - low < 1e-9:
        raise ValueError("heightmap is flat")
    return ((heightmap - low) / (high - low)).astype(np.float32)

def mountain_mask(config: TerrainConfig, offset) -> np.ndarray:
    """0-1 mask (region > 0.5 covers about mountain_coverage of map)"""
    if config.mountain_coverage >= 1.0:
        return np.ones((config.size, config.size), dtype=np.float32)
    field = normalize(fractal(config.size, offset, config.mask_scale, octaves=2))
    threshold = np.quantile(field, 1.0 - config.mountain_coverage)
    return smoothstep(
        threshold - config.mask_softness, threshold + config.mask_softness, field
    )