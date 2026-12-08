"""PYTHONPATH=. .venv/Scripts/python.exe ../../ProjektPrzejsciowy/experiments/diffusion/generate_tile.py --seed 12345 --land --out ../../ProjektPrzejsciowy/output/terrain_diffusion"""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from terrain_diffusion.inference.world_pipeline import WorldPipeline


def coarse_elevation_m(world, radius):
    raw = world.coarse[:, -radius:radius + 1, -radius:radius + 1]
    c0 = (raw[:-1] / raw[-1:])[0]
    return (torch.sign(c0) * torch.square(c0)).cpu().numpy()


def pick_land_cell(coarse, radius, min_elev_m):
    best = None
    for r in range(1, coarse.shape[0] - 1):
        for c in range(1, coarse.shape[1] - 1):
            if coarse[r - 1:r + 2, c - 1:c + 2].min() > min_elev_m:
                key = ((r - radius) ** 2 + (c - radius) ** 2, r, c)
                best = key if best is None or key < best else best
    if best is None:
        raise SystemExit(f"no land cell found within radius {radius}")
    return best[1] - radius, best[2] - radius


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="xandergos/terrain-diffusion-30m")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--i", type=int, default=0)
    parser.add_argument("--j", type=int, default=0)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--land", action="store_true")
    parser.add_argument("--land-radius", type=int, default=12)
    parser.add_argument("--land-min-m", type=float, default=100.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="output/terrain_diffusion")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    start = time.perf_counter()
    world = WorldPipeline.from_pretrained(args.model, seed=args.seed, latents_batch_size=1, log_mode="info")
    world.to(args.device)
    world.bind()
    loaded = time.perf_counter()
    with world:
        if args.land:
            ci, cj = pick_land_cell(coarse_elevation_m(world, args.land_radius), args.land_radius, args.land_min_m)
            args.i = ci * 256 + 128 - args.size // 2
            args.j = cj * 256 + 128 - args.size // 2
            print(f"land cell ({ci}, {cj}) -> region i {args.i}, j {args.j}")
        out = world.get(args.i, args.j, args.i + args.size, args.j + args.size, with_climate=False)
    elev = out["elev"].detach().cpu().numpy().astype(np.float32)
    done = time.perf_counter()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "raw.npy", elev)
    meta = {
        "model": args.model,
        "seed": args.seed,
        "land_search": {"radius": args.land_radius, "min_elev_m": args.land_min_m} if args.land else None,
        "region_ij": [args.i, args.j, args.i + args.size, args.j + args.size],
        "shape": list(elev.shape),
        "units": "meters, signed, 0 m = sea level",
        "pixel_size_m": float(world.native_resolution),
        "device": args.device,
        "load_s": round(loaded - start, 1),
        "generate_s": round(done - loaded, 1),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "versions": {p: version(p) for p in ("torch", "diffusers", "infinite-tensor", "numpy")},
    }
    (out_dir / "raw.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"elevation {elev.min():.1f}..{elev.max():.1f} m, below 0 m: {(elev < 0).mean() * 100:.1f} %")


if __name__ == "__main__":
    main()
