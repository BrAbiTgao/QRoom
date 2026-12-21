"""Compare per-arm session means and paired changes across the two restarts."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(folder, output):
    with (folder / "summary.csv").open() as f:
        means = {(r["case"], r["arm"]): float(r["mean_s"]) for r in csv.DictReader(f)}
    with (folder / "consistency.csv").open() as f:
        paired = [r for r in csv.DictReader(f) if r["reference"] == "lru"]
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": "#1f3141",
            "xtick.color": "#46576b",
            "ytick.color": "#34475c",
        }
    )
    fig = plt.figure(figsize=(12.8, 5.7))
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.2, 1],
        left=0.145,
        right=0.975,
        bottom=0.18,
        top=0.735,
        wspace=0.32,
    )
    ax = fig.add_subplot(grid[0, 0])
    scatter = fig.add_subplot(grid[0, 1])
    fig.text(
        0.036,
        0.90,
        "Copilot 轨迹回放：KV 受压时，联合策略能否缩短整条会话？",
        size=17,
        weight="bold",
    )
    fig.text(
        0.036,
        0.833,
        "每批 14 条会话，保留调用长度和相对间隔；首发压至 3 秒。每批独立重启、反序复测。",
        size=11,
    )
    colors = {"A": "#1f689a", "B": "#bd552e"}
    policies = [
        ("lru", "原生 FCFS"),
        ("q-lru", "只改回收"),
        ("pace", "只改调度"),
        ("q-pace", "联合策略"),
        ("q-depth", "回收 + 最长命中"),
    ]
    for panel in (ax, scatter):
        panel.set_axisbelow(True)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=6)
    ax.set_title(
        "整会话平均耗时（秒，越短越好）", loc="left", size=12, pad=12, weight="bold"
    )
    ax.set_yticks(range(5), [label for _, label in policies])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e3e8ee")
    ax.set_xlim(0, max(means.values()) * 1.30)
    for j, (arm, _) in enumerate(policies):
        for group, shift in [("A", -0.18), ("B", 0.18)]:
            y = j + shift
            v = [means[group + trial, arm] for trial in "12"]
            color = colors[group]
            ax.hlines(y, 0, max(v), lw=5, alpha=0.2, color=color)
            ax.scatter(v[0], y, s=45, color=color, marker="o")
            ax.scatter(
                v[1], y, s=62, edgecolor=color, facecolor="none", marker="s", lw=1.6
            )
            ax.annotate(
                f"{v[0]:.1f} / {v[1]:.1f}",
                (max(v), y),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    ax.get_yticklabels()[3].set_weight("bold")
    ax.set_xlabel("实心圆 / 空心方块：第一次 / 第二次", labelpad=8)
    scatter.set_title(
        "同一会话两次都变快了吗？", loc="left", size=12, pad=12, weight="bold"
    )
    values = [float(r[k]) for r in paired for k in ("first_pct", "second_pct")]
    lo = math.floor((min(values + [0]) - 4) / 10) * 10
    hi = math.ceil((max(values + [0]) + 4) / 10) * 10
    scatter.set_xlim(lo, hi)
    scatter.set_ylim(lo, hi)
    scatter.fill_between([lo, 0], lo, 0, color="#e4f3eb")
    scatter.plot([lo, hi], [lo, hi], lw=1, ls="--", color="#a5b2bd")
    scatter.axhline(0, color="#798895", lw=1)
    scatter.axvline(0, color="#798895", lw=1)
    scatter.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    scatter.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    scatter.set_xlabel("首次：联合策略相对原生的耗时变化", labelpad=8)
    scatter.set_ylabel("复测：耗时变化")
    for group, color in colors.items():
        part = [r for r in paired if r["group"] == group]
        scatter.scatter(
            [float(r["first_pct"]) for r in part],
            [float(r["second_pct"]) for r in part],
            s=50,
            color=color,
            edgecolors="white",
            linewidth=0.75,
            alpha=0.87,
            label=f"{group} 组",
        )
    for r in paired:
        if r["slower_both"] == "True":
            scatter.annotate(
                f"{r['group']} 组 #{r['sid']}",
                (float(r["first_pct"]), float(r["second_pct"])),
                xytext=(-9, -4),
                textcoords="offset points",
                ha="right",
                fontsize=9,
            )
    fig.legend(
        loc="upper right",
        bbox_to_anchor=(0.97, 0.955),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    count = sum(r["faster_both"] == "True" for r in paired)
    fig.text(
        0.57,
        0.028,
        f"每点一条会话。绿色区域：两次均变快（{count}/{len(paired)}）。",
        fontsize=10,
    )
    with output.open("xb") as f:
        fig.savefig(f, format="png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.folder, a.output)
