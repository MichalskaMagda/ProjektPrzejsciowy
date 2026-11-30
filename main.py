import argparse

from terrain.config import TerrainConfig
from terrain.export import export_terrain
from terrain.generator import generate_heightmap
from terrain.validation import validate_heightmap


def main():
    parser = argparse.ArgumentParser(description="default ")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output", default="output")
    args = parser.parse_args()

    config = TerrainConfig.from_json(args.config)
    heightmap = generate_heightmap(config)
    validate_heightmap(heightmap, config)
    export_terrain(heightmap, config, args.output)
    print(f"exported {config.size}x{config.size} terrain (seed={config.seed}) to {args.output}/")


if __name__ == "__main__":
    main()