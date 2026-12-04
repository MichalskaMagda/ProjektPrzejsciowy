import argparse

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.export import export_terrain
from terrain.generator import generate_heightmap
from terrain.validation import validate_analysis_maps, validate_heightmap


def main():
    parser = argparse.ArgumentParser(description="Generate, analyze and export a terrain.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--analysis", default="configs/analysis.json")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()

    config = TerrainConfig.from_json(args.config)
    analysis = AnalysisConfig.from_json(args.analysis)
    heightmap = generate_heightmap(config)
    validate_heightmap(heightmap, config)
    maps = analyze_terrain(heightmap, config, analysis)
    validate_analysis_maps(maps, config)
    export_terrain(heightmap, config, analysis, maps, args.output)
    print(f"exported {config.size}x{config.size} terrain (seed={config.seed}) to {args.output}/")


if __name__ == "__main__":
    main()