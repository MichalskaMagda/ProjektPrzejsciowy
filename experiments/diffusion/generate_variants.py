"""PYTHONPATH=".;../../ProjektPrzejsciowy/experiments/diffusion" .venv/Scripts/python.exe ../../ProjektPrzejsciowy/experiments/diffusion/generate_variants.py --out ../../ProjektPrzejsciowy/output/terrain_diffusion/variants [--only NAME ...]"""
import argparse
import gc
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from generate_tile import coarse_elevation_m, pick_land_cell
from terrain_diffusion.inference.world_pipeline import WorldPipeline

MODEL = "xandergos/terrain-diffusion-30m"
BASE_REGION = (512, 768)
CLIMATE_WET = {"temp_c": 10.0, "temp_std_c": 7.0, "precip_mm": 900.0, "precip_cv": 30.0}
CLIMATE_DRY = {"temp_c": 18.0, "temp_std_c": 9.0, "precip_mm": 150.0, "precip_cv": 80.0}


def sketch(elev_m, climate):
    return {"elev_m": elev_m, **climate}


VARIANTS = [
    {"name": "seed_1", "seed": 1, "region": "land"},
    {"name": "seed_2", "seed": 2, "region": "land"},
    {"name": "pool_2", "seed": 12345, "region": "land", "kwargs": {"coarse_pooling": 2}},
    {"name": "pool_4", "seed": 12345, "region": "land", "kwargs": {"coarse_pooling": 4}},
    {"name": "sketch_200", "seed": 12345, "region": BASE_REGION, "sketch": sketch(200.0, CLIMATE_WET)},
    {"name": "sketch_800", "seed": 12345, "region": BASE_REGION, "sketch": sketch(800.0, CLIMATE_WET)},
    {"name": "sketch_2000", "seed": 12345, "region": BASE_REGION, "sketch": sketch(2000.0, CLIMATE_WET)},
    {"name": "sketch_800_dry", "seed": 12345, "region": BASE_REGION, "sketch": sketch(800.0, CLIMATE_DRY)},
    {"name": "neighbor_east", "seed": 12345, "region": (BASE_REGION[0], BASE_REGION[1] + 256)},
]


def apply_sketch(world, s):
    values = [s["elev_m"], s["temp_c"], s["temp_std_c"] * 100.0, s["precip_mm"], s["precip_cv"]]
    world.set_periodic_conditioning_imports({k: np.full((4, 4), v, dtype=np.float32) for k, v in enumerate(values)})


def run_variant(v, out_dir, size, device):
    start = time.perf_counter()
    world = WorldPipeline.from_pretrained(MODEL, seed=v["seed"], latents_batch_size=1, log_mode="info", **v.get("kwargs", {}))
    world.to(device)
    if "sketch" in v:
        apply_sketch(world, v["sketch"])
    world.bind()
    with world:
        if v["region"] == "land":
            ci, cj = pick_land_cell(coarse_elevation_m(world, 12), 12, 100.0)
            i, j = ci * 256 + 128 - size // 2, cj * 256 + 128 - size // 2
        else:
            i, j = v["region"]
        elev = world.get(i, j, i + size, j + size, with_climate=False)["elev"].detach().cpu().numpy().astype(np.float32)
    seconds = time.perf_counter() - start
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "raw.npy", elev)
    meta = {
        "model": MODEL, "variant": v["name"], "seed": v["seed"], "kwargs": v.get("kwargs", {}),
        "sketch": v.get("sketch"), "region_ij": [i, j, i + size, j + size], "shape": list(elev.shape),
        "units": "meters, signed, 0 m = sea level", "pixel_size_m": float(world.native_resolution),
        "device": device, "total_s": round(seconds, 1), "python": sys.version.split()[0],
        "versions": {p: version(p) for p in ("torch", "diffusers", "infinite-tensor")},
    }
    (out_dir / "raw.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{v['name']:<16} region ({i}, {j})  {elev.min():8.1f} .. {elev.max():8.1f} m  {seconds:6.1f} s", flush=True)
    del world
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="output/terrain_diffusion/variants")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    for v in VARIANTS:
        if args.only and v["name"] not in args.only:
            continue
        out_dir = Path(args.out) / v["name"]
        if (out_dir / "raw.npy").exists():
            print(f"{v['name']:<16} exists, skipped", flush=True)
            continue
        torch.manual_seed(v["seed"])
        run_variant(v, out_dir, args.size, args.device)


if __name__ == "__main__":
    main()
