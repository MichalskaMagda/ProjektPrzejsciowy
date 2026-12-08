import json
from pathlib import Path

import numpy as np
from PIL import Image

from terrain.analysis import TERRAIN_CLASSES, AnalysisConfig
from terrain.config import TerrainConfig

FORMAT_VERSION = 2


def build_metadata(config: TerrainConfig, analysis: AnalysisConfig, map_names=()) -> dict:
    """Export of generated terrain data to .npy, png and terrain.json."""
    shape = [config.size, config.size]
    optional_files = {
        "rivers_map": {
            "dtype": "uint8",
            "shape": shape,
            "value_range": [0, 1],
            "description": "1 = river cell, 0 = other terrain",
        },
        "vegetation_map": {
            "dtype": "float32",
            "shape": shape,
            "value_range": [0.0, 1.0],
            "description": "vegetation density per cell",
        },
        "routes_map": {
            "dtype": "uint8",
            "shape": shape,
            "value_range": [0, 1],
            "description": "1 = cell used by at least one planned A* route",
        },
    }
    return {
        "format_version": FORMAT_VERSION,
        "resolution": config.size,
        "world": {
            "size": config.world_size,
            "height_scale": config.height_scale,
            "sample_spacing": config.world_size / (config.size - 1),
            "units": "world units",
        },
        "seed": config.seed,
        "generator": "fbm_base_with_ridged_mountain_mask",
        "config": config.to_dict(),
        "analysis": analysis.to_dict(),
        "terrain_classes": {str(class_id): name for class_id, name in TERRAIN_CLASSES.items()},
        "coordinate_system": {
            "array_index": "heightmap[row, col]",
            "x": "col * sample_spacing",
            "y": "row * sample_spacing",
            "height": "heightmap value * height_scale",
            "origin": "sample [0, 0] (top-left of the image) is at x=0, y=0",
            "godot_mapping": {"x": "x", "y": "height", "z": "y"},
        },
        "files": {
            "heightmap.npy": {
                "dtype": "float32",
                "shape": shape,
                "value_range": [0.0, 1.0],
                "description": "height as a fraction of height_scale (absolute, not min-max normalized); source of truth",
            },
            "heightmap.png": {
                "dtype": "uint8",
                "shape": shape,
                "description": "8-bit preview of heightmap.npy (value = round(h * 255))",
            },
            "slope_map.npy": {
                "dtype": "float32",
                "shape": shape,
                "unit": "degrees",
                "value_range": [0.0, 90.0],
                "description": "slope angle computed in world units",
            },
            "terrain_type_map.npy": {
                "dtype": "uint8",
                "shape": shape,
                "description": "terrain class id per sample, see terrain_classes",
            },
            "buildability_map.npy": {
                "dtype": "float32",
                "shape": shape,
                "value_range": [0.0, 1.0],
                "description": "1 = ideal for building, 0 = not buildable; water is 0",
            },
            **{
                f"{name}.npy": metadata
                for name, metadata in optional_files.items()
                if name in map_names
            },
        },
    }


def export_terrain(heightmap, config: TerrainConfig, analysis: AnalysisConfig, maps: dict, output_dir) -> dict:
    """Write heightmap.npy, heightmap.png and terrain.json to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "heightmap.npy", heightmap)
    for name, array in maps.items():
        np.save(output_dir / f"{name}.npy", array)

    preview = np.round(heightmap * 255).astype(np.uint8)
    Image.fromarray(preview).save(output_dir / "heightmap.png")

    metadata = build_metadata(config, analysis, maps.keys())
    (output_dir / "terrain.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata