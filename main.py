import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.export import export_terrain
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.routing import plan_nearest_neighbour_routes
from terrain.suitability import SettlementConfig, select_sites
from terrain.validation import (
    validate_analysis_maps,
    validate_environment_maps,
    validate_heightmap,
)
from terrain.vegetation import generate_vegetation


def main():
    parser = argparse.ArgumentParser(description="Generate, analyze and export a terrain.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--analysis", default="configs/analysis.json")
    parser.add_argument("--output", default="output")
    parser.add_argument(
        "--environment",
        action="store_true",
        help="also generate river and vegetation maps",
    )
    parser.add_argument(
        "--routes",
        action="store_true",
        help="select sites and generate A* routes over the environment maps",
    )
    args = parser.parse_args()

    config = TerrainConfig.from_json(args.config)
    analysis = AnalysisConfig.from_json(args.analysis)
    heightmap = generate_heightmap(config)
    validate_heightmap(heightmap, config)
    maps = analyze_terrain(heightmap, config, analysis)
    validate_analysis_maps(maps, config)
    if args.environment:
        maps["rivers_map"] = generate_rivers(heightmap, config, analysis)
        maps["vegetation_map"] = generate_vegetation(
            heightmap,
            maps["slope_map"],
            maps["rivers_map"],
            config,
            analysis,
        )
        validate_environment_maps(maps, config)
    if args.routes:
        if "rivers_map" not in maps or "vegetation_map" not in maps:
            maps["rivers_map"] = generate_rivers(heightmap, config, analysis)
            maps["vegetation_map"] = generate_vegetation(
                heightmap,
                maps["slope_map"],
                maps["rivers_map"],
                config,
                analysis,
            )
            validate_environment_maps(maps, config)
        settlements = SettlementConfig()
        sites = select_sites(
            heightmap,
            maps["slope_map"],
            maps["buildability_map"],
            config,
            settlements,
        )
        routes, maps["routes_map"] = plan_nearest_neighbour_routes(
            sites,
            heightmap,
            maps["slope_map"],
            maps["rivers_map"],
            maps["vegetation_map"],
            analysis,
            config,
        )
        validate_environment_maps(maps, config)
        routes_output = {
            "sites": sites,
            "routes": routes,
        }
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "routes.json").write_text(
            json.dumps(routes_output, indent=2),
            encoding="utf-8",
        )
        preview = np.zeros((*heightmap.shape, 3), dtype=np.float32)
        terrain_preview = np.clip(heightmap, 0.0, 1.0)
        preview[..., 0] = terrain_preview
        preview[..., 1] = terrain_preview
        preview[..., 2] = terrain_preview
        preview[maps["rivers_map"] > 0] = (0.08, 0.35, 0.75)
        preview[maps["vegetation_map"] > 0.5] = (
            0.25,
            0.55,
            0.25,
        )
        preview[maps["routes_map"] > 0] = (0.90, 0.10, 0.10)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(preview)
        for site in sites:
            color = "yellow" if site["kind"] == "large" else "orange"
            ax.scatter(
                site["col"],
                site["row"],
                c=color,
                s=90,
                edgecolors="black",
                linewidths=1.2,
                zorder=3,
            )
        ax.set_title("Terrain, rivers, vegetation and routes")
        ax.legend(
            handles=[
                Patch(facecolor=(0.08, 0.35, 0.75), label="Rivers"),
                Patch(facecolor=(0.25, 0.55, 0.25), label="Vegetation"),
                Patch(facecolor=(0.90, 0.10, 0.10), label="Routes"),
                Patch(facecolor="yellow", edgecolor="black", label="Large city"),
                Patch(facecolor="orange", edgecolor="black", label="Small city"),
            ],
            loc="lower left",
            framealpha=0.9,
        )
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_path / "routes_preview.png", dpi=150)
        plt.close(fig)
    export_terrain(heightmap, config, analysis, maps, args.output)
    print(f"exported {config.size}x{config.size} terrain (seed={config.seed}) to {args.output}/")


if __name__ == "__main__":
    main()