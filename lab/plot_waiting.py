"""Two different measurements: SWE replay and the small closed-loop service."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from waiting_report import tables


def plot(folder, path):
    cells = tables(folder / "p12-swe.csv")
    with (folder / "p12-locked.csv").open() as f:
        live = {
            (r["case"], r["source"]): r
            for r in csv.DictReader(f)
            if r["source"] == r["arm"] and r["estimate"] == "slots"
        }
    green, blue, red = "#007564", "#385792", "#c5472a"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=0.073, right=0.98, wspace=0.38, bottom=0.17, top=0.80)
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e4e6e9")
    a.set_title(
        "SWE replay   /   RR vs LRU, both notified", loc="left", weight="bold", pad=24
    )
    a.axvspan(5, 60, color="#ecf5ee", zorder=-2)
    for g, color, marker in [("A", green, "o"), ("B", blue, "^")]:
        xy = [
            (
                float(d["lru"]["miss_pct"]),
                100 * (1 - float(d["rr"]["unc99"]) / float(d["lru"]["unc99"])),
            )
            for (s, _, _, m), d in cells.items()
            if s == g and m == "end"
        ]
        a.scatter(
            *zip(*xy),
            marker=marker,
            color=color,
            s=38,
            alpha=0.8,
            label=f"{g} ({len(xy)} cells)",
            edgecolor="white",
            linewidth=0.45,
        )
    a.set(
        xlim=(-2, 102),
        ylim=(-2, 74),
        xlabel="LRU complete misses on return (%)",
        ylabel="Reduction in P99 uncached input (%)",
    )
    a.text(32.5, 70, "5-60% screening band", ha="center", fontsize=9, color=green)
    a.legend(frameon=False, loc="upper right", fontsize=9)
    b.set_title(
        "GPU probe   /   20 agents, 4 execution slots",
        loc="left",
        weight="bold",
        pad=24,
    )
    policies = ["lru", "rr", "q-lru", "q-rr", "q-auto-base-rr"]
    b.set_yticks(range(5), ["LRU", "RR", "Q-LRU", "Q-RR", "Q-Auto-Base-RR"])
    for i, arm in enumerate(policies):
        for k, case in enumerate(("pilot", "repeat")):
            r = live[case, arm]
            y = i - 0.18 + 0.36 * k
            early = float(r["before_enqueue"]) / int(r["returns"])
            late = float(r["while_queued"]) / int(r["returns"])
            b.barh(
                y,
                early,
                height=0.30,
                color=green,
                label="Before enqueue" if not (i or k) else None,
            )
            b.barh(
                y,
                late,
                left=early,
                height=0.30,
                color=red,
                label="While queued" if not (i or k) else None,
            )
            b.text(early + late + 110, y, f"{early + late:,.0f}", va="center", size=9)
    b.set(
        ylim=(4.55, -0.6),
        xlim=(0, 8600),
        xlabel="Mean lost KV tokens per return (first / reverse run)",
    )
    b.legend(loc="lower right", frameon=False, fontsize=9)
    with path.open("xb") as f:
        fig.savefig(f, dpi=144, format="png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.folder, a.output)
