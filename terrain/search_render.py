"""Pictures and GIF of a terrain search: best terrain so far, class shares vs target, loss, CMA-ES population."""
import io
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import Patch
from PIL import Image

from terrain.analysis import analyze_terrain
from terrain.generator import generate_heightmap
from terrain.terrain_search import BOUNDS, CLASSES, decode

LIGHT = LightSource(azdeg=315, altdeg=45)
CLASS_COLORS = ("#3b7dd8", "#9ccc65", "#e6d36a", "#c98a4b", "#7a5a4a")
CLASS_NAMES = ("woda", "płasko", "łagodnie", "stromo", "urwisko")


def terrain_view(ax, config, analysis, title=""):
    heightmap = generate_heightmap(config)
    types = analyze_terrain(heightmap, config, analysis)["terrain_type_map"]
    spacing = config.world_size / (config.size - 1)
    shade = LIGHT.hillshade(heightmap * config.height_scale, vert_exag=3, dx=spacing, dy=spacing)
    colors = ListedColormap(CLASS_COLORS)(types / 4.0)[..., :3]
    ax.imshow(colors * (0.45 + 0.55 * shade[..., None]))
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    return np.bincount(types.ravel(), minlength=5)[:5] / types.size * 100.0


def class_bars(ax, shares, target, labels):
    width = 0.8 / len(shares)
    handles = []
    for k, (values, label) in enumerate(zip(shares, labels)):
        style = {"edgecolor": "black", "alpha": 1.0 - 0.45 * k, "hatch": ("", "//", "..")[k % 3]}
        ax.bar(np.arange(5) + (k - (len(shares) - 1) / 2) * width, values, width, color=CLASS_COLORS, **style)
        handles.append(Patch(facecolor="#dddddd", label=label, **style))
    handles.append(ax.scatter(np.arange(5), target, marker="_", s=600, color="red", linewidth=3, label="cel",
                              zorder=3))
    ax.set_xticks(np.arange(5), CLASS_NAMES, fontsize=8)
    ax.set_ylabel("% mapy")
    ax.legend(handles=handles, fontsize=7)
    ax.grid(axis="y", alpha=0.3)


def _frames(entry):
    histories = (("coarse", entry["coarse_history"]), ("fine", entry["fine_history"]))
    frames, offset = [], 0
    for stage, history in histories:
        for generation in sorted({h["generation"] for h in history}):
            upto = [h for h in history if h["generation"] <= generation]
            current = [h for h in history if h["generation"] == generation]
            best = min(upto, key=lambda h: h["loss"])
            frames.append({"stage": stage, "generation": generation, "best": best, "current": current,
                           "evaluations": offset + len(upto)})
        offset += len(history)
    return frames


def draw_search_frame(fig, entry, frame, base, analysis, seed=11, name=""):
    fig.clear()
    grid = fig.add_gridspec(2, 3, width_ratios=(1.1, 1, 1), left=0.02, right=0.98, top=0.9, bottom=0.08,
                            wspace=0.3, hspace=0.45)
    stage = "etap 1: mapa 128" if frame["stage"] == "coarse" else "etap 2: mapa 256"
    fig.suptitle(f"CMA-ES, cel {name}: {stage}, pokolenie {frame['generation']}, "
                 f"{frame['evaluations']} ocen", fontsize=12)
    config = replace(decode(frame["best"]["x"], base), seed=seed)
    shares = terrain_view(fig.add_subplot(grid[:, 0]), config, analysis,
                          f"najlepszy dotąd teren (seed {seed}), błąd {frame['best']['loss']:.2f} pp")
    class_bars(fig.add_subplot(grid[0, 1]), [shares], entry["target"], ["teren"])

    ax = fig.add_subplot(grid[1, 1])
    coarse = [h["best_loss"] for h in entry["coarse_history"]]
    random = [h["best_loss"] for h in entry["random_history"]]
    fine = [h["best_loss"] for h in entry["fine_history"]]
    ax.plot(range(1, len(random) + 1), random, color="#999999", label="losowe (128)")
    ax.plot(range(1, len(coarse) + 1), coarse, color="#257de0", label="CMA-ES (128)")
    ax.plot(range(len(coarse) + 1, len(coarse) + len(fine) + 1), fine, color="#f47230", label="CMA-ES (256)")
    ax.axvline(frame["evaluations"], color="black", lw=1)
    hand = entry["hand_rmse"][entry["best_hand"]]
    ax.axhline(hand, color="#2ca02c", ls="--", label=f"ręczny {entry['best_hand']}")
    ax.set_yscale("log")
    ax.set_xlabel("liczba ocen")
    ax.set_title("najlepszy błąd (pp)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(grid[:, 2])
    names = list(BOUNDS)
    i, j = names.index("base_amplitude"), names.index("mountain_height")
    history = entry["coarse_history"] if frame["stage"] == "coarse" else entry["fine_history"]
    seen = [h for h in history if h["generation"] < frame["generation"]]
    for points, kwargs in ((seen, {"s": 10, "alpha": 0.25, "color": "#999999"}),
                           (frame["current"], {"s": 40, "c": [h["loss"] for h in frame["current"]],
                                               "cmap": "viridis_r", "edgecolor": "black"})):
        if points:
            xs = np.array([h["x"] for h in points])
            ax.scatter(BOUNDS[names[i]][0] + xs[:, i] * np.diff(BOUNDS[names[i]]),
                       BOUNDS[names[j]][0] + xs[:, j] * np.diff(BOUNDS[names[j]]), **kwargs)
    best = frame["best"]["x"]
    ax.scatter(BOUNDS[names[i]][0] + best[i] * np.diff(BOUNDS[names[i]]),
               BOUNDS[names[j]][0] + best[j] * np.diff(BOUNDS[names[j]]), marker="*", s=300, color="red",
               edgecolor="black", zorder=3)
    ax.set_xlim(*BOUNDS[names[i]])
    ax.set_ylim(*BOUNDS[names[j]])
    ax.set_xlabel(names[i])
    ax.set_ylabel(names[j])
    ax.set_title("populacja: szare = wcześniej, kolor = błąd, gwiazda = najlepszy", fontsize=9)
    ax.grid(alpha=0.3)
    return fig


def render_search_gif(path, entry, base, analysis, name="", dpi=60, ms=450):
    fig = plt.figure(figsize=(15, 6))
    frames = []
    for frame in _frames(entry):
        draw_search_frame(fig, entry, frame, base, analysis, name=name)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        frames.append(Image.open(buffer).convert("P", palette=Image.ADAPTIVE, colors=160))
    plt.close(fig)
    durations = [ms] * (len(frames) - 1) + [ms * 6]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return path


def last_frame(entry):
    return _frames(entry)[-1]
