"""Visualize queue contribution and repeatability on the P16 GPU replay."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(folder, out):
    with (folder / "groups.csv").open() as f:
        parts = {
            (r["case"], r["arm"], r["group"]): float(r["per_session_queue_s"])
            for r in csv.DictReader(f)
        }
    with (folder / "checks.csv").open() as f:
        checks = sorted(csv.DictReader(f), key=lambda r: r["case"])
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": "#213448",
            "xtick.color": "#46576b",
            "ytick.color": "#34475c",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.8, 5.6))
    fig.subplots_adjust(left=0.12, right=0.975, top=0.72, wspace=0.25, bottom=0.21)
    fig.text(
        0.035, 0.897, "工作集感知准入：谁先开始，谁先完成？", size=17, weight="bold"
    )
    fig.text(
        0.035,
        0.82,
        "Copilot 轨迹重放    /    A、B 各 14 条短会话    /    相同 Q-LRU 回收、4 个执行槽、8,191 个可用页",
        size=11,
    )
    for axis in (a, b):
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=6)
        axis.grid(axis="x", color="#e3e8ee")
    a.set_title(
        "首测：每条会话累计排队时间（秒）", loc="left", size=12, weight="bold", pad=14
    )
    b.set_title(
        "Q-Set 相对 Q-Depth 的变化（左侧更好）",
        loc="left",
        size=12,
        weight="bold",
        pad=14,
    )
    arms = ["q-pace", "q-depth", "q-bound", "q-set"]
    items = [(g, arm) for g in ("A1", "B1") for arm in arms]
    y = [0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6]
    a.set_yticks(y, [f"{g[0]}   Q-{arm[2:].title()}" for g, arm in items])
    a.invert_yaxis()
    offsets = [0.0] * len(y)
    for group, label, color in [
        ("first", "首轮", "#325c83"),
        ("short", "短回访", "#269684"),
        ("long", "长回访", "#d67d43"),
    ]:
        values = [parts[g, arm, group] for g, arm in items]
        a.barh(y, values, height=0.69, left=offsets, color=color, label=label)
        offsets = [x + v for x, v in zip(offsets, values, strict=True)]
    for i, x in zip(y, offsets, strict=True):
        a.text(x + 0.45, i, f"{x:.1f}", va="center", size=9)
    a.set_xlim(0, max(offsets) * 1.17)
    b.axvline(0, color="#6a7886", lw=1.1)
    b.set_yticks(range(len(checks)), [r["case"] for r in checks])
    b.invert_yaxis()
    b.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    bounds = [0]
    for k, (field, name, color) in enumerate(
        [
            ("vs_depth_pct", "平均 JCT", "#804b76"),
            ("cold_pct", "首轮平均 TTFT", "#158278"),
            ("worst_queue_pct", "最长排队", "#456690"),
        ]
    ):
        values = [float(r[field]) for r in checks]
        yy = [i + (k - 1) * 0.235 for i in range(len(checks))]
        b.barh(yy, values, height=0.19, color=color, label=name)
        bounds.extend(values)
        for i, x in zip(yy, values, strict=True):
            b.text(
                x + (0.45 if x >= 0 else -0.45),
                i,
                f"{x:+.1f}%",
                ha="left" if x >= 0 else "right",
                va="center",
                size=8,
            )
    pad = (max(bounds) - min(bounds)) * 0.19
    b.set_xlim(min(bounds) - pad, max(bounds) + pad)
    for axis in (a, b):
        axis.legend(
            loc="upper center",
            ncol=3,
            bbox_to_anchor=(0.5, -0.092),
            frameon=False,
            fontsize=9,
        )
    fig.text(
        0.035,
        0.027,
        "长回访：即使上次可复用的完整页全部命中，仍需预填充超过 2,048 个 token。1 为首测，2 为重启反序复测。",
        fontsize=9,
    )
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    plot(a.folder, a.out)
