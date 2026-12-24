"""Annealed Langevin sampling of city layouts (score-based, after NCSN: Song & Ermon 2019).

The site model gives an unnormalized density p(x) ~ exp(beta * logit(score(x))) per city kind.
Like a diffusion sampler, cities start as pure noise and follow the score of p smoothed with
Gaussians of decreasing sigma (coarse layout first, local detail last), plus a repulsion term for
min_gap. A final noise-free snap picks the best valid cell nearby. Not a trained network: the
density comes from the hand-set site model, the sampling procedure is the diffusion idea.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from terrain.site_features import FEATURE_NAMES
from terrain.site_model import site_score_map
from terrain.suitability import _fits_gap


@dataclass(frozen=True)
class SamplerConfig:
    levels: int = 8
    sigma_max: float = 24.0
    sigma_min: float = 1.0
    steps: int = 30
    step_scale: float = 0.5
    beta: float = 1.0
    repulsion: float = 1.0
    snap_window: int = 3

    def __post_init__(self):
        if self.levels < 1 or self.steps < 1:
            raise ValueError("levels and steps must be >= 1")
        if not 0.0 < self.sigma_min <= self.sigma_max:
            raise ValueError("sigmas must satisfy 0 < sigma_min <= sigma_max")
        if self.step_scale <= 0 or self.beta <= 0 or self.repulsion < 0 or self.snap_window < 0:
            raise ValueError("step_scale and beta must be > 0, repulsion and snap_window >= 0")

    def to_dict(self):
        return asdict(self)


def prepare_score_maps(heightmap, slope_map, buildability, config, analysis, settlements, model, rivers_map=None):
    """{kind: (score, features)} for the large and small city radius."""
    maps = {}
    for kind, radius in (("large", settlements.large_radius), ("small", settlements.small_radius)):
        score, _, features = site_score_map(heightmap, slope_map, buildability, config, analysis, model, radius,
                                            rivers_map)
        maps[kind] = (score, features)
    return maps


def _log_density(score, beta):
    clipped = np.clip(score.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logit = np.log(clipped / (1.0 - clipped))
    return beta * np.where(score > 0, logit, -15.0)


def _score_fields(score, sampler):
    """Gradient fields of log(p * N(sigma)) for every noise level, coarse to fine."""
    density = np.exp(_log_density(score, sampler.beta) - _log_density(score, sampler.beta).max())
    sigmas = np.geomspace(sampler.sigma_max, sampler.sigma_min, sampler.levels)
    fields = []
    for sigma in sigmas:
        smoothed = np.log(gaussian_filter(density, sigma, mode="constant") + 1e-12)
        fields.append((sigma, np.gradient(smoothed)))
    return fields


def _layout_kinds(settlements):
    return ["large"] * settlements.large_count + ["small"] * settlements.small_count


def sample_layout(score_maps, heightmap, slope_map, config, settlements, model, sampler=SamplerConfig(),
                  seed: int = 0, fields=None, return_trajectory: bool = False):
    """One layout; cities that cannot be snapped to a valid cell are dropped (may return fewer)."""
    rng = np.random.default_rng(seed)
    spacing = config.world_size / (config.size - 1)
    kinds = _layout_kinds(settlements)
    radius = {"large": settlements.large_radius, "small": settlements.small_radius}
    fields = fields or {kind: _score_fields(score_maps[kind][0], sampler) for kind in set(kinds)}
    margin = np.array([radius[k] / spacing for k in kinds])
    low, high = margin, config.size - 1 - margin
    x = rng.uniform(low[:, None], high[:, None], size=(len(kinds), 2))
    separation = np.array([[(radius[a] + radius[b] + settlements.min_gap) / spacing for b in kinds] for a in kinds])
    trajectory = [x.copy()]
    for level in range(sampler.levels):
        for _ in range(sampler.steps):
            drift = np.zeros_like(x)
            for i, kind in enumerate(kinds):
                sigma, (g_row, g_col) = fields[kind][level]
                coords = x[i][:, None]
                drift[i] = [map_coordinates(g_row, coords, order=1)[0], map_coordinates(g_col, coords, order=1)[0]]
            delta = x[:, None, :] - x[None, :, :]
            distance = np.linalg.norm(delta, axis=-1) + np.eye(len(kinds))
            push = np.clip(separation - distance, 0.0, None) * (1 - np.eye(len(kinds)))
            drift += sampler.repulsion * (push[..., None] * delta / distance[..., None]).sum(axis=1)
            alpha = sampler.step_scale * sigma ** 2
            step = np.clip(alpha / 2 * drift, -2 * sigma, 2 * sigma)
            x = np.clip(x + step + np.sqrt(alpha) * rng.standard_normal(x.shape), low[:, None], high[:, None])
        trajectory.append(x.copy())
    sites = _snap(x, kinds, score_maps, heightmap, slope_map, config, settlements, model, sampler)
    return (sites, np.array(trajectory)) if return_trajectory else sites


def _snap(x, kinds, score_maps, heightmap, slope_map, config, settlements, model, sampler):
    spacing = config.world_size / (config.size - 1)
    radius = {"large": settlements.large_radius, "small": settlements.small_radius}
    placed = []
    window = sampler.snap_window
    for position, kind in zip(x, kinds):
        score, features = score_maps[kind]
        row0, col0 = np.round(position).astype(int)
        best = None
        for row in range(max(0, row0 - window), min(config.size, row0 + window + 1)):
            for col in range(max(0, col0 - window), min(config.size, col0 + window + 1)):
                value = float(score[row, col])
                inside = radius[kind] <= col * spacing <= config.world_size - radius[kind] and \
                    radius[kind] <= row * spacing <= config.world_size - radius[kind]
                if value < model.min_score or not inside:
                    continue
                if not _fits_gap(row, col, radius[kind], placed, spacing, settlements.min_gap):
                    continue
                if best is None or value > best[0]:
                    best = (value, row, col)
        if best is None:
            continue
        value, row, col = best
        placed.append({
            "id": len(placed), "kind": kind, "row": row, "col": col, "x": col * spacing, "y": row * spacing,
            "radius": float(radius[kind]), "elevation": float(heightmap[row, col]) * config.height_scale,
            "slope": float(slope_map[row, col]), "suitability": value,
            "features": {name: float(features[name][row, col]) for name in FEATURE_NAMES},
        })
    return placed


def sample_layouts(score_maps, heightmap, slope_map, config, settlements, model, sampler=SamplerConfig(),
                   n_samples: int = 16, seed: int = 0) -> list:
    kinds = set(_layout_kinds(settlements))
    fields = {kind: _score_fields(score_maps[kind][0], sampler) for kind in kinds}
    return [sample_layout(score_maps, heightmap, slope_map, config, settlements, model, sampler, seed + i, fields)
            for i in range(n_samples)]
