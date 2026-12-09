import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def run_pipeline(
    config_path,
    output_path,
    include_environment,
    include_routes=False,
    city_method="greedy",
    route_method="pairwise",
):
    command = [
        sys.executable,
        str(ROOT / "main.py"),
        "--config",
        str(config_path),
        "--analysis",
        str(ROOT / "configs" / "analysis.json"),
        "--output",
        str(output_path),
    ]
    if include_environment:
        command.append("--environment")
    if include_routes:
        command.append("--routes")
        command.extend([
            "--city-method",
            city_method,
            "--route-method",
            route_method,
        ])
    subprocess.run(command, check=True, cwd=ROOT)


with tempfile.TemporaryDirectory() as temporary_directory:
    temporary_directory = Path(temporary_directory)
    config = json.loads((ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    config["size"] = 32
    config_path = temporary_directory / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    for include_environment, include_routes, city_method, route_method in (
        (False, False, "greedy", "pairwise"),
        (True, False, "greedy", "pairwise"),
        (True, True, "greedy", "pairwise"),
        (True, True, "genetic", "nearest"),
        (True, True, "genetic", "pairwise"),
        (True, True, "genetic", "mst"),
    ):
        output_path = temporary_directory / (
            f"output-{include_environment}-{include_routes}-{city_method}-{route_method}"
        )
        run_pipeline(
            config_path,
            output_path,
            include_environment,
            include_routes,
            city_method,
            route_method,
        )
        metadata = json.loads((output_path / "terrain.json").read_text(encoding="utf-8"))

        if not include_environment:
            assert "rivers_map.npy" not in metadata["files"]
            assert "vegetation_map.npy" not in metadata["files"]
            continue

        rivers = np.load(output_path / "rivers_map.npy")
        vegetation = np.load(output_path / "vegetation_map.npy")

        assert metadata["files"]["rivers_map.npy"]["dtype"] == str(rivers.dtype)
        assert metadata["files"]["vegetation_map.npy"]["dtype"] == str(vegetation.dtype)
        assert rivers.shape == vegetation.shape == (32, 32)
        assert set(np.unique(rivers)).issubset({0, 1})
        assert np.isfinite(vegetation).all()
        assert vegetation.min() >= 0.0 and vegetation.max() <= 1.0
        assert np.all(vegetation[rivers > 0] == 0.0)
        if include_routes:
            assert "routes_map.npy" in metadata["files"]
            routes = np.load(output_path / "routes_map.npy")
            routes_json = json.loads((output_path / "routes.json").read_text(encoding="utf-8"))
            assert routes.shape == (32, 32)
            assert set(np.unique(routes)).issubset({0, 1})
            assert set(routes_json).issuperset({"sites", "routes"})

print("environment pipeline check passed")
