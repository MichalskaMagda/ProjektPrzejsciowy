"""PYTHONPATH=. .venv/Scripts/python.exe ../../ProjektPrzejsciowy/experiments/diffusion/generate_from_sketch.py --dir ../../ProjektPrzejsciowy/output/terrain_diffusion/from_ours [--seed 12345] [--elev-snr 0.1]"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from terrain_diffusion.inference.world_pipeline import WorldPipeline

MODEL = "xandergos/terrain-diffusion-30m"
PAD = 64
CLIMATE = {1: 10.0, 2: 700.0, 3: 900.0, 4: 30.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="output/terrain_diffusion/from_ours")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--elev-snr", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    folder = Path(args.dir)
    sketch = np.load(folder / "sketch.npy")
    cells = sketch.shape[0]
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    snr = [args.elev_snr, 0.5, 0.5, 0.5, 0.5]
    world = WorldPipeline.from_pretrained(MODEL, seed=args.seed, latents_batch_size=1, log_mode="info", cond_snr=snr)
    world.to(args.device)
    world.set_custom_conditioning_import(0, np.pad(sketch, PAD, mode="edge"), 0, 0, default_value=-1000.0, rebuild=False)
    for channel, value in CLIMATE.items():
        world.set_custom_conditioning_import(channel, np.full((cells + 2 * PAD,) * 2, value, np.float32), 0, 0,
                                             default_value=value, rebuild=False)
    world.bind()
    with world:
        a, b = PAD * 256, (PAD + cells) * 256
        elev = world.get(a, a, b, b, with_climate=False)["elev"].detach().cpu().numpy().astype(np.float32)
    seconds = time.perf_counter() - start

    np.save(folder / "raw.npy", elev)
    meta = {"model": MODEL, "seed": args.seed, "cond_snr": snr, "sketch_cells": cells, "climate_internal_units": CLIMATE,
            "shape": list(elev.shape), "units": "meters, signed, 0 m = sea level", "pixel_size_m": float(world.native_resolution),
            "device": args.device, "total_s": round(seconds, 1), "python": sys.version.split()[0],
            "versions": {p: version(p) for p in ("torch", "diffusers", "infinite-tensor")}}
    (folder / "raw.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{elev.shape}, {elev.min():.1f}..{elev.max():.1f} m, {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main()
