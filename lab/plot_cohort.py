"""Draw P18 resource controls or held-out completion curves from audited tables."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

NAVY = "#20384f"
GREEN = "#08796b"
RED = "#c55131"
AMBER = "#d69528"
GREY = "#8794a1"


def read(folder, name):
    with (folder / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6eb", linewidth=0.8)


def resources(folder, out):
    rows = {
        (int(r["slots"]), r["arm"]): r
        for r in read(folder, "summary")
        if r["budget"] == "2048" and r["pages"] == "8191"
    }
    ns = [4, 8, 16, 32]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=0.065, bottom=0.23, top=0.77, right=0.98, wspace=0.2)
    fig.suptitle(
        "相同 36 个任务  |  增加运行名额后，瓶颈从槽位转向 KV 容量",
        x=0.04,
        ha="left",
        fontsize=17,
        weight="bold",
    )
    for ax in (a, b):
        clean(ax)
        ax.set_xticks(range(4), [f"{n} 槽" for n in ns])
    a.set_title("每个 Agent 的平均完成时间（秒）", loc="left", pad=16)
    for j, (name, label, col) in enumerate(
        [
            ("lru", "FCFS", GREY),
            ("q-lru", "仅改回收", AMBER),
            ("q-pace", "Q-Pace", RED),
            ("q-depth", "Q-Depth", GREEN),
        ]
    ):
        values = [float(rows[n, name]["mean_s"]) for n in ns]
        bars = a.bar(
            [i + 0.202 * (j - 1.5) for i in range(4)],
            values,
            color=col,
            width=0.19,
            label=label,
        )
        if name == "q-depth":
            a.bar_label(bars, fmt="%.0f", padding=3, color=GREEN, weight="bold")
    a.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        frameon=False,
        fontsize=9,
        columnspacing=1,
    )
    b.set_title("Q-Depth 有积压时，各类受阻调度步占比", loc="left", pad=16)
    reasons = [
        ("slot_blocks", "名额耗尽", NAVY),
        ("budget_blocks", "计算预算耗尽", AMBER),
        ("kv_blocks", "KV 受阻", RED),
        ("other_blocks", "其他", GREY),
    ]

    def count(n, k):
        return int(rows[n, "q-depth"][k])

    bottom = [0] * 4
    for key, name, col in reasons:
        vals = [100 * count(n, key) / sum(count(n, k) for k, *_ in reasons) for n in ns]
        if max(vals):
            b.bar(range(4), vals, bottom=bottom, width=0.61, color=col, label=name)
            for i, v in enumerate(vals):
                if v > 13:
                    b.text(
                        i,
                        bottom[i] + v / 2,
                        f"{v:.1f}%",
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=11,
                        weight="bold",
                    )
            bottom = [m + n for m, n in zip(vals, bottom, strict=True)]
    b.set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
    b.set_ylim(0, 115)
    for i, n in enumerate(ns):
        b.text(i, 105, f"峰值 {count(n, 'peak_running')}", ha="center", fontsize=10)
    b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(out, dpi=144)
    plt.close(fig)


def curves(folder, out, cases, arms):
    rows = read(folder, "sessions")
    cols = {
        "q-depth": NAVY,
        "q-fixed": GREY,
        "q-four": GREY,
        "q-five": GREY,
        "q-room": GREEN,
        "q-room-fair": RED,
        "q-room-job": AMBER,
        "q-room-miss": RED,
    }
    labels = {
        "q-depth": "Q-Depth (16)",
        "q-four": "Q-Depth (4)",
        "q-five": "Q-Depth (5)",
        "q-fixed": "Q-Depth (6)",
        "q-room": "Q-Room",
        "q-room-fair": "Q-Room-Fair",
        "q-room-job": "Q-Room + Job",
        "q-room-miss": "Q-Room + Miss",
    }
    fig, axes = plt.subplots(
        (len(cases) + 1) // 2,
        2,
        figsize=(11.6, 3.4 * ((len(cases) + 1) // 2) + 1.0),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.073, bottom=0.09, top=0.81, right=0.98, wspace=0.15, hspace=0.45
    )
    fig.suptitle(
        "整组任务完成进程  |  曲线越低，仍未完成的任务越少",
        x=0.05,
        ha="left",
        fontsize=17,
        weight="bold",
    )
    selected = [r for r in rows if r["case"] in cases and r["arm"] in arms]
    xmax = max(float(r["finish_s"]) for r in selected)
    for ax, case in zip(axes.flat, cases):
        clean(ax)
        for arm in arms:
            events = []
            for r in selected:
                if r["case"] == case and r["arm"] == arm:
                    events.extend(
                        [(float(r["start_s"]), 1), (float(r["finish_s"]), -1)]
                    )
            if not events:
                raise ValueError((case, arm))
            xs, ys = [0], [0]
            for t, d in sorted(events):
                xs.append(t)
                ys.append(ys[-1] + d)
            xs.append(xmax)
            ys.append(0)
            ax.step(xs, ys, where="post", lw=2, c=cols[arm], label=labels[arm])
        ax.set_title(case, loc="left", weight="bold")
        ax.set_xlim(0, xmax)
        ax.set_xlabel("从首次提交起（秒）")
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("未完成任务数")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.057, 0.932),
        ncol=len(arms),
        frameon=False,
    )
    fig.savefig(out, dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--arms", nargs="+")
    a = p.parse_args()
    plt.rcParams.update(
        {
            "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
        }
    )
    if a.cases:
        curves(a.folder, a.out, a.cases, a.arms)
    else:
        resources(a.folder, a.out)
