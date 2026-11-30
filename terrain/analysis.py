import numpy as np

from terrain.config import TerrainConfig


def compute_slope_map(heightmap: np.ndarray, config: TerrainConfig) -> np.ndarray:
    """Return the slope angle (0-90).
    # (jeden z atrybutow do buildabuility map, TODO implementacja innych parametrow w klasyfikacji)
    """
    spacing = config.world_size / (config.size - 1)
    elevation = heightmap.astype(np.float64) * config.height_scale
    d_row, d_col = np.gradient(elevation, spacing)
    return np.degrees(np.arctan(np.hypot(d_row, d_col))).astype(np.float32)