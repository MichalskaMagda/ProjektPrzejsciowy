import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from terrain.analysis import AnalysisConfig, analyze_terrain, resolve_water_level
from terrain.config import TerrainConfig
from terrain.export import export_terrain
from terrain.generator import generate_heightmap
from terrain.hydrology import generate_rivers
from terrain.routing import (
    plan_mst_routes,
    plan_nearest_neighbour_routes,
    plan_pairwise_routes,
    summarize_route_cost,
)
from terrain.suitability import (
    SettlementConfig,
    select_sites,
    select_sites_genetic,
    weighted_site_buildability,
)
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
    parser.add_argument(
        "--city-method",
        choices=("greedy", "genetic"),
        default="greedy",
        help="method used to select settlement locations",
    )
    parser.add_argument(
        "--route-method",
        choices=("nearest", "pairwise", "mst"),
        default="pairwise",
        help="method used to connect settlement locations",
    )
    parser.add_argument("--large-cities", type=int, default=1)
    parser.add_argument("--small-cities", type=int, default=3)
    args = parser.parse_args()

    config = TerrainConfig.from_json(args.config)
    analysis = AnalysisConfig.from_json(args.analysis)
    heightmap = generate_heightmap(config)
    validate_heightmap(heightmap, config)
    analysis = resolve_water_level(heightmap, analysis)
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
        settlements = SettlementConfig(
            large_count=args.large_cities,
            small_count=args.small_cities,
        )
        settlement_buildability = weighted_site_buildability(
            heightmap,
            maps["slope_map"],
            maps["vegetation_map"],
            maps["rivers_map"],
            maps["buildability_map"],
            analysis,
        )
        if args.city_method == "genetic":
            sites = select_sites_genetic(
                heightmap,
                maps["slope_map"],
                settlement_buildability,
                config,
                settlements,
            )
        else:
            sites = select_sites(
                heightmap,
                maps["slope_map"],
                settlement_buildability,
                config,
                settlements,
            )
        if args.route_method == "nearest":
            routes, maps["routes_map"] = plan_nearest_neighbour_routes(
                sites,
                heightmap,
                maps["slope_map"],
                maps["rivers_map"],
                maps["vegetation_map"],
                analysis,
                config,
            )
        elif args.route_method == "pairwise":
            routes, maps["routes_map"] = plan_pairwise_routes(
                sites,
                heightmap,
                maps["slope_map"],
                maps["rivers_map"],
                maps["vegetation_map"],
                analysis,
                config,
            )
        else:
            routes, maps["routes_map"] = plan_mst_routes(
                sites,
                heightmap,
                maps["slope_map"],
                maps["rivers_map"],
                maps["vegetation_map"],
                analysis,
                config,
            )
        for route in routes:
            economic, ecological = summarize_route_cost(
                [tuple(cell) for cell in route["path"]],
                heightmap,
                maps["slope_map"],
                maps["rivers_map"],
                maps["vegetation_map"],
                analysis,
                config,
            )
            route["economic_cost"] = economic
            route["ecological_cost"] = ecological
            river_runs = 0
            in_river = False
            for row, col in route["path"]:
                is_river = maps["rivers_map"][row, col] > 0
                if is_river and not in_river:
                    river_runs += 1
                    in_river = True
                elif not is_river:
                    in_river = False
            route["river_crossings"] = river_runs
        validate_environment_maps(maps, config)
        routes_output = {
            "city_method": args.city_method,
            "route_method": args.route_method,
            "sites": sites,
            "routes": routes,
            "total_economic_cost": sum(
                route["economic_cost"] for route in routes
            ),
            "total_ecological_cost": sum(
                route["ecological_cost"] for route in routes
            ),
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