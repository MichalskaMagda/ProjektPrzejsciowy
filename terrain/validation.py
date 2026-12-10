import numpy as np

from terrain.config import TerrainConfig


def validate_heightmap(heightmap: np.ndarray, config: TerrainConfig) -> None:
    """raise default valueerros for cli run"""
    expected_shape = (config.size, config.size)
    if heightmap.shape != expected_shape:
        raise ValueError(f"expected shape {expected_shape}, got {heightmap.shape}")
    if heightmap.dtype != np.float32:
        raise ValueError(f"expected dtype float32, got {heightmap.dtype}")
    if not np.isfinite(heightmap).all():
        raise ValueError("heightmap contains NaN or inf")
    if heightmap.min() < 0.0 or heightmap.max() > 1.0:
        raise ValueError("heightmap values must be in [0, 1]")



def validate_analysis_maps(maps: dict, config: TerrainConfig) -> None:
    shape = (config.size, config.size)
    expected = {
        "slope_map": np.float32,
        "terrain_type_map": np.uint8,
        "buildability_map": np.float32,
    }
    for name, dtype in expected.items():
        array = maps[name]
        if array.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
        if array.dtype != dtype:
            raise ValueError(f"{name}: expected dtype {np.dtype(dtype)}, got {array.dtype}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or inf")
    if maps["slope_map"].min() < 0.0 or maps["slope_map"].max() >= 90.0:
        raise ValueError("slope_map values must be in [0, 90)")
    if maps["buildability_map"].min() < 0.0 or maps["buildability_map"].max() > 1.0:
        raise ValueError("buildability_map values must be in [0, 1]")


def validate_environment_maps(maps: dict, config: TerrainConfig) -> None:
    shape = (config.size, config.size)
    expected = {
        "rivers_map": np.uint8,
        "vegetation_map": np.float32,
    }
    for name, dtype in expected.items():
        array = maps[name]
        if array.shape != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
        if array.dtype != dtype:
            raise ValueError(f"{name}: expected dtype {np.dtype(dtype)}, got {array.dtype}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN or inf")
    if not np.isin(maps["rivers_map"], (0, 1)).all():
        raise ValueError("rivers_map values must be 0 or 1")
    if maps["vegetation_map"].min() < 0.0 or maps["vegetation_map"].max() > 1.0:
        raise ValueError("vegetation_map values must be in [0, 1]")
    if "routes_map" in maps:
        routes_map = maps["routes_map"]
        if routes_map.shape != shape:
            raise ValueError(f"routes_map: expected shape {shape}, got {routes_map.shape}")
        if routes_map.dtype != np.uint8:
            raise ValueError(
                f"routes_map: expected dtype uint8, got {routes_map.dtype}"
            )
        if not np.isin(routes_map, (0, 1)).all():
            raise ValueError("routes_map values must be 0 or 1")