"""python experiments/diffusion/run_external.py [--raw output/terrain_diffusion/raw.npy]"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
from matplotlib.patches import Circle, Patch

from terrain.analysis import TERRAIN_CLASSES, AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.suitability import SettlementConfig, select_sites
from terrain.validation import validate_analysis_maps, validate_heightmap

DEFAULTS = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
ANALYSIS = AnalysisConfig.from_json(ROOT / "configs/analysis.json")
CLASS_COLORS = ["#257de0", "#f3e3c3", "#e3b46b", "#c4702a", "#6e3210"]
SITE_COLORS = {"large": "#257de0", "small": "#f47230"}
LIGHT = LightSource(azdeg=315, altdeg=45)
LAND = ListedColormap(plt.cm.terrain(np.linspace(0.25, 1.0, 256)))


def from_meters(elevation_m, pixel_size_m, unit_m=10.0):
    n = min(elevation_m.shape)
    elev = np.asarray(elevation_m, dtype=np.float64)[:n, :n]
    base = min(float(elev.min()), 0.0)
    span = float(elev.max()) - base
    config = TerrainConfig(**{**DEFAULTS, "size": n,
                              "world_size": pixel_size_m * (n - 1) / unit_m, "height_scale": span / unit_m})
    analysis = AnalysisConfig(**{**ANALYSIS.to_dict(), "water_level": max(0.0, -base / span)})
    return config, ((elev - base) / span).astype(np.float32), analysis


def plot_overview(path, heightmap, maps, sites, config, title):
    spacing = config.world_size / (config.size - 1)
    extent = (0, config.world_size, config.world_size, 0)
    height = heightmap * config.height_scale
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6))
    axes[0].imshow(LIGHT.shade(height, cmap=LAND, vert_exag=2, dx=spacing, dy=spacing, blend_mode="soft"), extent=extent)
    axes[0].set_title("relief")
    axes[1].imshow(maps["terrain_type_map"], cmap=ListedColormap(CLASS_COLORS),
                   norm=BoundaryNorm(np.arange(-0.5, 5.5), 5), extent=extent, interpolation="nearest")
    axes[1].set_title("terrain classes")
    axes[2].imshow(LIGHT.hillshade(height, vert_exag=3, dx=spacing, dy=spacing), cmap="gray", vmin=0, vmax=1, extent=extent)
    axes[2].set_title(f"{len(sites)} of 4 sites")
    for s in sites:
        color = SITE_COLORS[s["kind"]]
        axes[2].add_patch(Circle((s["x"], s["y"]), s["radius"], facecolor=color, alpha=0.4, edgecolor=color, lw=1.5))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [Patch(facecolor=c, edgecolor="#555555", label=TERRAIN_CLASSES[k]) for k, c in enumerate(CLASS_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(ROOT / "output/terrain_diffusion/raw.npy"))
    parser.add_argument("--unit-m", type=float, default=10.0)
    args = parser.parse_args()

    raw_path = Path(args.raw)
    meta = json.loads(raw_path.with_suffix(".json").read_text(encoding="utf-8"))
    elevation_m = np.load(raw_path)
    config, heightmap, analysis = from_meters(elevation_m, meta["pixel_size_m"], args.unit_m)
    validate_heightmap(heightmap, config)
    maps = analyze_terrain(heightmap, config, analysis)
    validate_analysis_maps(maps, config)
    sites = select_sites(heightmap, maps["slope_map"], maps["buildability_map"], config, SettlementConfig())

    print(f"input: {elevation_m.shape[0]} x {elevation_m.shape[1]} px, {meta['pixel_size_m']:.0f} m/px, "
          f"height {elevation_m.min():.1f}..{elevation_m.max():.1f} m (seed {meta['seed']})")
    print(f"converted: world_size {config.world_size:.1f}, height_scale {config.height_scale:.1f}, "
          f"water_level {analysis.water_level:.4f}")
    shares = np.bincount(maps["terrain_type_map"].ravel(), minlength=5) / maps["terrain_type_map"].size * 100
    print("classes: " + ", ".join(f"{TERRAIN_CLASSES[k]} {shares[k]:.1f} %" for k in range(5)))
    print(f"sites found: {len(sites)} of 4")
    for s in sites:
        print(f"  {s['kind']:5s} row {s['row']:3d} col {s['col']:3d} suitability {s['suitability']:.3f}")

    out = raw_path.parent / "overview.png"
    plot_overview(out, heightmap, maps, sites, config, f"Terrain Diffusion ({meta['model']}, seed {meta['seed']})")
    print("saved", out)


if __name__ == "__main__":
    main()
