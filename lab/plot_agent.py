"""P17: pressure sensitivity, queue time shifts and paired Agent outcomes."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def plot(screen, report, out):
    cpu = read(screen / "summary.csv")
    tasks = read(report / "sessions.csv")
    summary = {(r["case"], r["arm"]): r for r in read(report / "summary.csv")}
    navy, red, green, grey = "#253854", "#bc512c", "#087b73", "#8393a7"
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
        }
    )
    fig = plt.figure(figsize=(12.8, 8.6))
    layout = fig.add_gridspec(
        2,
        2,
        left=0.079,
        right=0.968,
        top=0.87,
        bottom=0.1,
        wspace=0.24,
        hspace=0.53,
        height_ratios=[1, 1.2],
    )
    a, b, c = (
        fig.add_subplot(layout[0, 0]),
        fig.add_subplot(layout[0, 1]),
        fig.add_subplot(layout[1, :]),
    )
    fig.suptitle(
        "Agent 公平性  |  被超次数、排队时间和任务完成时间分开看",
        x=0.045,
        ha="left",
        y=0.974,
        fontsize=18,
        weight="bold",
    )
    for ax in (a, b, c):
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e1e6eb", lw=0.9)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.axhline(0, lw=0.8, color=grey)
    a.set_title(
        "留出日模拟  /  多轮重复被超的会话比例", loc="left", fontsize=12, pad=14
    )
    for j, (arm, color) in enumerate(
        [("q-set", red), ("q-agent", green), ("q-depth", navy)]
    ):
        sub = [
            r
            for r in cpu
            if r["split"] == "test" and r["step_ms"] == "18" and r["arm"] == arm
        ]
        vals = [100 * int(r["repeated"]) / int(r["agents"]) for r in sub]
        a.bar(
            [i + 0.24 * (j - 1) for i in range(3)],
            vals,
            width=0.215,
            color=color,
            label=arm.title(),
        )
    a.set_xticks(range(3), ["3 秒", "30 秒", "90 秒"])
    a.set_xlabel("14 个 Agent 的首发时间跨度")
    a.set_ylim(0, 40)
    a.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    a.legend(frameon=False, loc="upper right")
    cases = ["E1", "E2", "F1", "F2"]

    def delta(case, key):
        return float(summary[case, "q-agent"][key]) - float(
            summary[case, "q-depth"][key]
        )

    b.set_title(
        "实机  /  相比 Q-Depth，每个任务平均变化（秒）", loc="left", fontsize=12, pad=14
    )
    for i, (k, label, color) in enumerate(
        [
            ("first_wait_s", "首轮等待", green),
            ("later_wait_s", "回访等待", red),
            ("mean_s", "整任务 JCT", navy),
        ]
    ):
        b.bar(
            [j + 0.24 * (i - 1) for j in range(4)],
            [delta(case, k) for case in cases],
            width=0.215,
            color=color,
            label=label,
        )
    b.set_xticks(range(4), cases)
    b.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    c.set_title(
        "实机  /  每个 Agent 相比 Q-Depth 的 JCT 变化，正值表示变慢",
        loc="left",
        fontsize=12,
        pad=16,
    )
    changes = {
        (int(r["sid"]), r["case"][1]): float(r["change_pct"])
        for r in tasks
        if r["arm"] == "q-agent"
    }
    x = list(range(28))
    y1, y2 = ([changes[i, t] for i in x] for t in ("1", "2"))
    c.vlines(x, y1, y2, color=grey, lw=1.4)
    c.scatter(x, y1, color=navy, s=34, label="首测", zorder=4)
    c.scatter(
        x,
        y2,
        facecolors="white",
        s=34,
        edgecolors=green,
        linewidths=1.7,
        label="反序复测",
        zorder=5,
    )
    c.axhline(25, ls="--", lw=1.3, color=red, label="个体退化上限 +25%")
    c.axvline(13.5, ls=":", lw=1, color=grey)
    c.set_xticks(x)
    c.set_xlim(-0.8, 27.8)
    c.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    c.set_xlabel("留出日匿名会话编号（0 至 13 为 E 组，14 至 27 为 F 组）")
    c.legend(
        frameon=False, loc="lower right", ncol=3, bbox_to_anchor=(1, 1.015), fontsize=9
    )
    fig.savefig(out, dpi=156)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("screen", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.screen, a.report, a.output)
