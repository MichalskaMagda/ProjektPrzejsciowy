"""Frames and GIF of a WorldSimulation run: terrain, traffic on roads, cities, metric curves."""
import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LogNorm
from matplotlib.patches import Circle
from PIL import Image
from scipy.ndimage import grey_dilation

LIGHT = LightSource(azdeg=315, altdeg=45)
CURVES = (("population", "ludność", "#257de0"), ("cities", "miasta", "#f47230"),
          ("gini", "Gini ludności", "#2ca02c"), ("road_length", "długość dróg", "#9467bd"))


def _thick(values, mask, levels):
    out = np.where(mask, values, 0.0)
    for threshold, size in levels:
        out = np.maximum(out, grey_dilation(np.where(mask & (values >= threshold), values, 0.0), size=size))
    return out


def draw_frame(fig, snapshot, history, heightmap, maps, config, flow_norm, title=""):
    fig.clear()
    grid = fig.add_gridspec(len(CURVES), 2, width_ratios=(1.25, 1), wspace=0.12, hspace=0.6,
                            left=0.01, right=0.98, top=0.93, bottom=0.06)
    ax = fig.add_subplot(grid[:, 0])
    extent = (0, config.world_size, config.world_size, 0)
    spacing = config.world_size / (config.size - 1)
    ax.imshow(LIGHT.hillshade(heightmap * config.height_scale, vert_exag=3, dx=spacing, dy=spacing),
              cmap="gray", vmin=-0.3, vmax=1.2, extent=extent)
    water = (maps["terrain_type_map"] == 0) | (maps["rivers_map"] > 0)
    ax.imshow(np.ma.masked_where(~water, water), cmap="winter", alpha=0.7, extent=extent)
    flow, roads = snapshot["traffic"], snapshot["roads"]
    walk = (flow > 0) & ~roads
    ax.imshow(np.ma.masked_where(~walk, walk), cmap="Greys", vmin=0, vmax=1.5, alpha=0.5, extent=extent,
              interpolation="nearest")
    high = flow_norm.vmax
    road_flow = _thick(np.maximum(flow, flow_norm.vmin), roads, ((high * 0.05, 3), (high * 0.3, 5)))
    ax.imshow(np.ma.masked_where(road_flow <= 0, road_flow), cmap="inferno_r", norm=flow_norm, extent=extent,
              interpolation="nearest")
    for city in snapshot["cities"]:
        new = city["founded"] > 0
        color = "#f47230" if new else "#257de0"
        ax.add_patch(Circle((city["x"], city["y"]), city["radius"], color=color, alpha=0.25))
        ax.add_patch(Circle((city["x"], city["y"]), city["radius"], fill=False, color=color, lw=2))
        ax.text(city["x"], city["y"], f"{city['population'] / 1000:.1f}k", ha="center", va="center", fontsize=8,
                color="white", fontweight="bold")
    total = sum(c["population"] for c in snapshot["cities"])
    ax.set_title(f"{title}epoka {snapshot['epoch']}: {len(snapshot['cities'])} miast, {total / 1000:.1f}k mieszk.",
                 fontsize=11)
    ax.text(0.01, 0.01, "drogi: kolor i grubość = ruch (model grawitacyjny), szare = podróż bez drogi",
            transform=ax.transAxes, fontsize=7, color="black", backgroundcolor="white")
    ax.set_xticks([])
    ax.set_yticks([])
    epochs = [m["epoch"] for m in history]
    for k, (key, label, color) in enumerate(CURVES):
        curve = fig.add_subplot(grid[k, 1])
        values = [m[key] for m in history]
        curve.plot(epochs, values, color="#cccccc", lw=1)
        upto = snapshot["epoch"] + 1
        curve.plot(epochs[:upto], values[:upto], color=color, lw=2)
        curve.scatter(epochs[upto - 1], values[upto - 1], color=color, s=20, zorder=3)
        curve.set_title(label, fontsize=9)
        curve.tick_params(labelsize=7)
        curve.grid(alpha=0.3)
    return fig


def flow_norm_for(snapshots):
    peak = max(float(s["traffic"].max()) for s in snapshots.values())
    return LogNorm(vmin=max(peak * 1e-3, 1e-9), vmax=max(peak, 1e-9))


def render_gif(path, snapshots, history, heightmap, maps, config, title="", dpi=60, ms=350):
    norm = flow_norm_for(snapshots)
    fig = plt.figure(figsize=(12, 6))
    frames = []
    for epoch in sorted(snapshots):
        draw_frame(fig, snapshots[epoch], history, heightmap, maps, config, norm, title)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        frames.append(Image.open(buffer).convert("P", palette=Image.ADAPTIVE, colors=128))
    plt.close(fig)
    durations = [ms] * (len(frames) - 1) + [ms * 6]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    return path
