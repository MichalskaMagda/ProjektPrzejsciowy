"""python experiments/diffusion/make_sketch.py --profile mountains --cells 4"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap

CELL_M = 256 * 30.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="mountains")
    parser.add_argument("--cells", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "output/terrain_diffusion/from_ours"))
    args = parser.parse_args()

    defaults = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    own = json.loads((ROOT / f"configs/{args.profile}.json").read_text(encoding="utf-8"))
    config = TerrainConfig(**{**defaults, **own})
    analysis = AnalysisConfig.from_json(ROOT / "configs/analysis.json")
    heightmap = generate_heightmap(config)

    unit_m = args.cells * CELL_M / config.world_size
    elevation_m = (heightmap - analysis.water_level) * config.height_scale * unit_m
    n = config.size - config.size % args.cells
    block = n // args.cells
    sketch = elevation_m[:n, :n].reshape(args.cells, block, args.cells, block).mean(axis=(1, 3))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ours_m.npy", elevation_m.astype(np.float32))
    np.save(out / "sketch.npy", sketch.astype(np.float32))
    meta = {"profile": args.profile, "seed": config.seed, "cells": args.cells, "unit_m": unit_m,
            "ours_pixel_m": config.world_size / (config.size - 1) * unit_m, "cell_m": CELL_M,
            "sea_level": "our water_level mapped to 0 m"}
    (out / "sketch.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"our map {elevation_m.min():.0f}..{elevation_m.max():.0f} m; sketch {args.cells}x{args.cells}:")
    print(np.round(sketch).astype(int))


if __name__ == "__main__":
    main()
