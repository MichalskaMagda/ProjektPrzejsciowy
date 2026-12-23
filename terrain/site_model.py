"""Parametric city site model: hard rules + logistic score over disc features.

Heuristic: the default weights are set by hand. They live in JSON so they can later be
fitted or optimized (see CLAUDE.md, research directions).
"""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from terrain.analysis import AnalysisConfig
from terrain.config import TerrainConfig
from terrain.site_features import FEATURE_NAMES, compute_site_features
from terrain.suitability import SettlementConfig, _fits_gap

RULES = ("water_share", "unbuildable_share", "slope_max", "flood_margin")


@dataclass(frozen=True)
class SiteModelConfig:
    """
    score = sigmoid(bias + w_buildability * buildability + w_slope * slope_mean / slope_scale
                    + w_water * exp(-gap_to_water / water_scale) + w_growth * growth
                    + w_flood * clip(flood_margin / flood_scale, 0, 1)),
    set to 0 where a rule fails. Scales and margins in world units, slopes in degrees.
    """

    bias: float = -4.0
    w_buildability: float = 6.0
    w_slope: float = -2.0
    w_water: float = 1.5
    w_growth: float = 1.5
    w_flood: float = 1.0
    slope_scale: float = 15.0
    water_scale: float = 150.0
    flood_scale: float = 10.0
    max_water_share: float = 0.0
    max_unbuildable_share: float = 0.25
    max_slope: float = 25.0
    min_flood_margin: float = 2.0
    min_score: float = 0.5

    def __post_init__(self):
        if min(self.slope_scale, self.water_scale, self.flood_scale) <= 0:
            raise ValueError("slope_scale, water_scale and flood_scale must be > 0")
        if not 0.0 <= self.max_water_share <= 1.0 or not 0.0 <= self.max_unbuildable_share <= 1.0:
            raise ValueError("share limits must be in [0, 1]")
        if not 0.0 < self.max_slope <= 90.0:
            raise ValueError("max_slope must be in (0, 90]")
        if not 0.0 <= self.min_score < 1.0:
            raise ValueError("min_score must be in [0, 1)")

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return asdict(self)


def rule_masks(features: dict, model: SiteModelConfig) -> dict:
    return {
        "water_share": features["water_share"] <= model.max_water_share + 1e-9,
        "unbuildable_share": features["unbuildable_share"] <= model.max_unbuildable_share,
        "slope_max": features["slope_max"] <= model.max_slope,
        "flood_margin": features["flood_margin"] >= model.min_flood_margin,
    }


def model_score(features: dict, model: SiteModelConfig, radius: float) -> np.ndarray:
    gap = np.maximum(features["water_distance"] - radius, 0.0)
    z = (
        model.bias
        + model.w_buildability * features["buildability"]
        + model.w_slope * features["slope_mean"] / model.slope_scale
        + model.w_water * np.exp(-gap / model.water_scale)
        + model.w_growth * features["growth"]
        + model.w_flood * np.clip(features["flood_margin"] / model.flood_scale, 0.0, 1.0)
    )
    return 1.0 / (1.0 + np.exp(-z))


def site_score_map(heightmap, slope_map, buildability, config: TerrainConfig, analysis: AnalysisConfig,
                   model: SiteModelConfig, radius: float, rivers_map=None):
    """Return (score, rules_ok, features); score is 0 where any rule fails."""
    features = compute_site_features(heightmap, slope_map, buildability, config, analysis, radius, rivers_map)
    ok = np.logical_and.reduce(list(rule_masks(features, model).values()))
    score = np.where(ok, model_score(features, model, radius), 0.0)
    return score.astype(np.float32), ok, features


def site_violations(site: dict, features: dict, model: SiteModelConfig) -> list:
    row, col = site["row"], site["col"]
    return [name for name, mask in rule_masks(features, model).items() if not mask[row, col]]


def select_sites_model(heightmap, slope_map, buildability, config: TerrainConfig, analysis: AnalysisConfig,
                       settlements: SettlementConfig, model: SiteModelConfig, rivers_map=None) -> list:
    """Greedy placement like select_sites, but ranked by the model score and without a fallback:
    a site that breaks a rule or scores below min_score is never placed. Keys as select_sites + features."""
    spacing = config.world_size / (config.size - 1)
    rows, cols = np.indices(heightmap.shape)
    placed = []
    for kind, radius, count in (
        ("large", settlements.large_radius, settlements.large_count),
        ("small", settlements.small_radius, settlements.small_count),
    ):
        if count == 0:
            continue
        score, _, features = site_score_map(
            heightmap, slope_map, buildability, config, analysis, model, radius, rivers_map
        )
        inside = (
            (cols * spacing >= radius) & (cols * spacing <= config.world_size - radius)
            & (rows * spacing >= radius) & (rows * spacing <= config.world_size - radius)
        )
        eligible = np.flatnonzero((score >= model.min_score) & inside)
        order = eligible[np.argsort(-score.ravel()[eligible], kind="stable")]
        found = 0
        for index in order:
            row, col = divmod(int(index), heightmap.shape[1])
            if not _fits_gap(row, col, radius, placed, spacing, settlements.min_gap):
                continue
            placed.append({
                "id": len(placed),
                "kind": kind,
                "row": row,
                "col": col,
                "x": col * spacing,
                "y": row * spacing,
                "radius": float(radius),
                "elevation": float(heightmap[row, col]) * config.height_scale,
                "slope": float(slope_map[row, col]),
                "suitability": float(score[row, col]),
                "features": {name: float(features[name][row, col]) for name in FEATURE_NAMES},
            })
            found += 1
            if found == count:
                break
    return placed
