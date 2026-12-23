import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection


def fan(paths, title, path, shown=900, animate=False):
    n, m = paths.shape
    end = paths[:, -1]
    lo, hi = np.quantile(end, [0.0005, 0.9985])
    cmap = plt.get_cmap("cool")
    fig, (ax, hx) = plt.subplots(1, 2, figsize=(10, 5.6), width_ratios=[4, 1], sharey=True,
                                 facecolor="#07070d")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.1, wspace=0.04)
    x = np.arange(m)
    sub = paths[:shown]
    # Colour follows rank, so the spread stays readable whatever the price scale.
    colour = cmap((np.searchsorted(np.sort(end), sub[:, -1]) / n))
    lines = LineCollection([], colors=colour, linewidths=0.45, alpha=0.45)
    ax.add_collection(lines)
    q = np.quantile(paths, [0.05, 0.5, 0.95], axis=0)
    curves = [ax.plot([], [], c, lw=w)[0] for c, w in (("#ff5964", 1.4), ("white", 2), ("#ff5964", 1.4))]
    ax.set(xlim=(0, m - 1), ylim=(min(lo, paths[:, 0].min()) * 0.95, hi * 1.03),
           xlabel="trading days ahead", ylabel="price ($)")
    bins = np.linspace(*ax.get_ylim(), 70)
    mid = (bins[1:] + bins[:-1]) / 2
    counts = np.histogram(end, bins)[0]
    ranks = np.searchsorted(np.sort(end), mid) / n
    bars = hx.barh(mid, np.zeros_like(mid), height=(bins[1] - bins[0]) * 0.8, color=cmap(ranks))
    hx.set_xlim(0, counts.max() * 1.05)
    hx.set_xticks([])
    for a in (ax, hx):
        a.set_facecolor("#07070d")
        a.tick_params(colors="#9aa0b5")
        for s in a.spines.values():
            s.set_visible(False)
    ax.xaxis.label.set_color("#9aa0b5")
    ax.yaxis.label.set_color("#9aa0b5")
    fig.text(0.07, 0.93, title, color="white", fontsize=15, weight="bold")
    fig.text(0.07, 0.885, f"{n:,} simulated futures, {shown:,} drawn. White: median. Red: 5th and 95th percentile.",
             color="#9aa0b5", fontsize=9.5)

    def draw(k):
        lines.set_segments([np.column_stack([x[:k], row[:k]]) for row in sub])
        for c, y in zip(curves, q):
            c.set_data(x[:k], y[:k])
        h = np.histogram(paths[:, k - 1], bins)[0]
        for b, v in zip(bars, h * min(1, counts.max() / h.max())):
            b.set_width(v)

    if animate:
        steps = list(np.unique(np.linspace(2, m, 36).astype(int))) + [m] * 12
        FuncAnimation(fig, draw, frames=steps).save(path, writer="pillow", fps=12, dpi=72)
    else:
        draw(m)
        fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
