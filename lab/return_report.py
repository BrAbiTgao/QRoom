"""Revalidate P14 snapshots and report same-cell changes against FCFS + Q-LRU."""

import argparse
from collections import defaultdict
from pathlib import Path

from copilot_replay import save
from return_probe import LAB, report


def pairs(rows):
    cells = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        cells[row["case"]][row["arm"]][row["group"]] = row
    for case, policy in cells.items():
        ref = policy["q-lru"]
        for arm, groups in policy.items():
            if arm == "q-lru":
                continue
            item = {"case": case, "arm": arm}
            for label, group, field in [
                ("return_avg", "return", "mean_ms"),
                ("return_p99", "return", "p99_ms"),
                ("second_avg", "second", "mean_ms"),
                ("later_avg", "later", "mean_ms"),
                ("first_avg", "first", "mean_ms"),
                ("first_p99", "first", "p99_ms"),
                ("all_avg", "all", "mean_ms"),
                ("all_p99", "all", "p99_ms"),
                ("all_wait_max", "all", "max_queue_ms"),
                ("elapsed", "all", "seconds"),
                ("throughput", "all", "tps"),
                ("cpu", "all", "cpu_us"),
            ]:
                item[label + "_pct"] = 100 * (
                    groups[group][field] / ref[group][field] - 1
                )
            delta = groups["return"]["lost"] - ref["return"]["lost"]
            item.update(
                lost_delta=delta,
                peak_passes=groups["all"]["peak_passes"],
                promoted=groups["all"]["promoted"],
            )
            yield item


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("stages", nargs="+")
    a = p.parse_args()
    rows = [
        r for stage in a.stages for r in report(LAB / "runs" / ("p14-" + stage), stage)
    ]
    table = list(pairs(rows))
    for r in table:
        print(
            r["case"],
            r["arm"],
            *(round(v, 2) for k, v in r.items() if k not in ("case", "arm")),
        )
    save(a.folder / "p14-complete.csv", rows)
    save(a.folder / "p14-pairs.csv", table)
