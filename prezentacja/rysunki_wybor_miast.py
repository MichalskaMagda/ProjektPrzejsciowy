"""Rysunki do PRZEWODNIK.md: jak select_sites wybiera miasta, krok po kroku.

Uruchomienie (z katalogu ProjektPrzejsciowy): python prezentacja/rysunki_wybor_miast.py
Wynik: prezentacja/img/wybor_miast_kroki.png, prezentacja/img/wybor_miast_ranking.png
"""
import json
import os
import sys
from pathlib import Path

if not Path("terrain").is_dir():
    os.chdir("..")
sys.path.insert(0, os.getcwd())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import Circle

from terrain.analysis import AnalysisConfig, analyze_terrain
from terrain.config import TerrainConfig
from terrain.generator import generate_heightmap
from terrain.suitability import SettlementConfig, compute_site_suitability, select_sites

PROFILE, SEED = "hills", 12345
OUT = Path("prezentacja/img")
OUT.mkdir(parents=True, exist_ok=True)

defaults = json.loads(Path("configs/default.json").read_text(encoding="utf-8"))
overrides = json.loads(Path(f"configs/{PROFILE}.json").read_text(encoding="utf-8"))
config = TerrainConfig(**{**defaults, **overrides, "seed": SEED})
analysis = AnalysisConfig.from_json("configs/analysis.json")
st = SettlementConfig()

heightmap = generate_heightmap(config)
maps = analyze_terrain(heightmap, config, analysis)
build = maps["buildability_map"]
sites = select_sites(heightmap, maps["slope_map"], build, config, st)

W = config.world_size
spacing = W / (config.size - 1)
ext = (0, W, W, 0)
rows, cols = np.indices(heightmap.shape)
X, Y = cols * spacing, rows * spacing
shade = LightSource(azdeg=315, altdeg=45).hillshade(heightmap * config.height_scale, dx=spacing, dy=spacing)


def inside(radius):
    return (X >= radius) & (X <= W - radius) & (Y >= radius) & (Y <= W - radius)


def forbidden(radius, placed):
    mask = np.zeros(heightmap.shape, bool)
    for s in placed:
        mask |= np.hypot(X - s["x"], Y - s["y"]) - radius - s["radius"] < st.min_gap
    return mask


def draw(ax, placed, color="red", gap=False, radius=None):
    for s in placed:
        ax.add_patch(Circle((s["x"], s["y"]), s["radius"], fill=False, ec=color, lw=2))
        ax.plot(s["x"], s["y"], "+", color=color, ms=9, mew=2)
        if gap:
            ax.add_patch(Circle((s["x"], s["y"]), s["radius"] + st.min_gap + radius,
                                fill=False, ec=color, lw=1.2, ls="--"))


def base(ax, title):
    ax.imshow(shade, cmap="gray", extent=ext)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, W)
    ax.set_ylim(W, 0)


large, smalls = sites[0], sites[1:]
score_L = compute_site_suitability(build, config, st.large_radius)
score_S = compute_site_suitability(build, config, st.small_radius)
growth_L = compute_site_suitability(build, config, 2 * st.large_radius)
ok_L = (score_L >= st.min_suitability) & inside(st.large_radius)
ok_S = (score_S >= st.min_suitability) & inside(st.small_radius) & ~forbidden(st.small_radius, [large])

fig, axes = plt.subplots(2, 3, figsize=(13, 8.8))
a = axes.ravel()

im = a[0].imshow(build, cmap="Greens", vmin=0, vmax=1, extent=ext)
a[0].set_title("1. zdatność", fontsize=11)
fig.colorbar(im, ax=a[0], shrink=0.75)

im = a[1].imshow(score_L, cmap="Greens", vmin=0, vmax=1, extent=ext)
a[1].add_patch(Circle((150, 150), st.large_radius, fill=False, ec="k", lw=1.5))
a[1].text(150, 150, "r = 100", ha="center", va="center", fontsize=8)
a[1].set_title("2. ocena (r = 100)", fontsize=11)
fig.colorbar(im, ax=a[1], shrink=0.75)

base(a[2], f"3. ocena ≥ {st.min_suitability}")
a[2].imshow(np.ma.masked_where(~ok_L, ok_L), cmap="autumn_r", alpha=0.55, extent=ext)
a[2].add_patch(plt.Rectangle((st.large_radius,) * 2, W - 2 * st.large_radius, W - 2 * st.large_radius,
                             fill=False, ec="k", ls=":", lw=1))

base(a[3], f"4. duże: {large['suitability']:.3f}")
a[3].imshow(np.ma.masked_where(~ok_L, ok_L), cmap="autumn_r", alpha=0.3, extent=ext)
draw(a[3], [large])

base(a[4], f"5. strefa {st.large_radius + st.min_gap + st.small_radius:.0f}")
a[4].imshow(np.ma.masked_where(~ok_S, ok_S), cmap="winter", alpha=0.45, extent=ext)
draw(a[4], [large], gap=True, radius=st.small_radius)

base(a[5], f"6. {len(sites)} z {1 + st.small_count}")
draw(a[5], [large])
for i, s in enumerate(smalls, 1):
    draw(a[5], [s], color="deepskyblue")
    a[5].text(s["x"], s["y"] - s["radius"] - 15, f"{i}: {s['suitability']:.3f}", color="#004b8d",
              ha="center", fontsize=9, weight="bold")
for ax in a:
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / "wybor_miast_kroki.png", dpi=110)

# Ranking: ocena + 0.1 * zapas (remisy)
rank = score_L + st.growth_weight * growth_L
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, field, title in ((axes[0], growth_L, "zapas (r = 200)"),
                         (axes[1], np.where(ok_L, rank, np.nan), "ocena + 0.1 × zapas")):
    im = ax.imshow(field, cmap="viridis", extent=ext)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    draw(ax, [large], color="red")
fig.tight_layout()
fig.savefig(OUT / "wybor_miast_ranking.png", dpi=110)

for s in sites:
    print(f"{s['kind']:<6} x={s['x']:.1f} y={s['y']:.1f} ocena={s['suitability']:.3f} slope={s['slope']:.1f}")
print(f"kandydaci duże: {ok_L.mean() * 100:.1f} %, małe po wykluczeniu: {ok_S.mean() * 100:.1f} %")
