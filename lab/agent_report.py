"""P17: rebuild per-Agent ledgers and verify fairness and JCT separately."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean

from agent_lane import choose
from agent_probe import PHASES, matrix
from agent_screen import exposure
from copilot_replay import save
from jct_probe import PAGES
from jct_report import pct
from p11 import rid
from working_lane import LIMIT
from working_report import measure


def decisions(snap, rows, capacity):
    """Independent reconstruction from enqueue and successful allocation clocks."""
    enq = {rid(k): t for k, t, *_ in snap["enqueue"]}
    events = [(rid(k), t, h) for k, t, h, _ in snap["admit"]]
    recorded = {rid(d[0]): d for d in snap["decisions"]}
    by_id = {k: r for (k, _, _), r in zip(events, rows, strict=True)}
    if len(recorded) != len(snap["decisions"]) or set(by_id) != set(enq):
        raise ValueError("Invalid admission or decision IDs")
    waiting = dict.fromkeys(enq, 0)
    history = defaultdict(lambda: (0, 0))
    streak = 0
    for key, time, hit in events:
        row = by_id[key]
        sid = row["sid"]
        if key in recorded:
            _, now, active, projected, view, pos = recorded.pop(key)
            window = [k for k in waiting if enq[k] <= now][:32]
            if (
                not enq[key] <= now <= time
                or not 0 <= pos < len(window)
                or window[pos] != key
            ):
                raise ValueError("Invalid candidate order or timestamp")
            if active < 0 or projected != active + sum(
                by_id[k]["prompt"] for k in window
            ):
                raise ValueError("Invalid footprint")
            expected = []
            for k in window:
                wait, spent = history[by_id[k]["sid"]]
                expected.append(
                    (by_id[k]["prompt"], now - enq[k], waiting[k], wait, spent)
                )
                if spent + waiting[k] >= LIMIT:
                    break
            for v, e, k in zip(view, expected, window[: len(expected)], strict=True):
                if (v[0], *v[2:]) != e or not 0 <= v[1] <= snap["entry_tokens"][k]:
                    raise ValueError("Incorrect Agent history or hit")
            pressure = projected / capacity

            rank = partial(choose, view, pressure, streak)

            if rank("q-agent") != pos or view[pos][1] != hit:
                raise ValueError("Agent decision mismatch")
            # With a private append-only chain, matching at later admission
            # implies some live prefix now. Not visible to the policy.
            behind = sum(bool(by_id[k]["admit_hit"]) for k in window[len(view) :])
            head = view[0]
            yield {
                "case": row["case"],
                "sid": sid,
                "call": row["call"],
                "rank": row["admit_rank"],
                "position": pos,
                "window": len(window),
                "eligible": len(view),
                "streak": streak,
                "projected": projected,
                "active": active,
                "pressure": pressure > 1,
                "head_spent": head[3] + head[5],
                "head_wait_s": (head[2] + head[4]) / 1e9,
                "past_wait_s": view[pos][4] / 1e9,
                "past_passes": view[pos][5],
                "truncated": len(view) < len(window),
                "warm_behind": behind,
                "cold_blocking": not hit and behind > 0,
                "release": pos != rank("q-credit"),
                "credit": pos != rank("q-release"),
                "vs_cap": pos != rank("q-cap"),
            }
        elif key != next(iter(waiting)):
            raise ValueError("Unexplained reorder")
        moved = key != next(iter(waiting))
        streak = streak + 1 if moved else 0
        for k in waiting:
            if k == key:
                break
            waiting[k] += 1
            if history[by_id[k]["sid"]][1] + waiting[k] > LIMIT:
                raise ValueError("Cumulative bypass limit exceeded")
        wait, spent = history[sid]
        if waiting[key] != row["passed_by"]:
            raise ValueError("Invalid observed pass count")
        history[sid] = (wait + time - enq[key], spent + waiting.pop(key))
    if waiting or recorded:
        raise ValueError("Incomplete Agent ledger")


def metrics(totals, pairs, calls):
    lookup = defaultdict(list)
    for r in calls:
        lookup[r["arm"], r["sid"]].append(r)
    for p in pairs:
        chain = lookup[p["arm"], p["sid"]]
        p.update(exposure(chain))
        if (
            p["passes"] != p["session_passes"]
            or abs(p["first_wait_s"] + p["later_wait_s"] - p["queue_s"]) > 1e-6
        ):
            raise ValueError("Invalid session accounting")
    for arm, t in totals.items():
        tasks = [p for p in pairs if p["arm"] == arm]
        t.update(
            {
                k: sum(r[k] for r in tasks)
                for k in ("repeated", "severe", "twice12", "over12")
            }
        )
        t.update(
            first_wait_s=mean(r["first_wait_s"] for r in tasks),
            later_wait_s=mean(r["later_wait_s"] for r in tasks),
            max_total_wait_s=max(r["queue_s"] for r in tasks),
            worst_sid=max(tasks, key=lambda p: p["change_pct"])["sid"],
            worst_pct=max(p["change_pct"] for p in tasks),
            slower25=sum(p["change_pct"] > 25 for p in tasks),
        )


def gates(totals):
    t, ref = totals["q-agent"], totals["q-depth"]
    speed = t["mean_pct"] <= -3 and t["faster"] >= 8 and t["p95_pct"] <= 5
    wait = pct(t["max_total_wait_s"], ref["max_total_wait_s"])
    bounded = t["max_session_passes"] <= LIMIT
    fair = bounded and wait <= 0 and t["worst_pct"] <= 25
    return {
        "case": t["case"],
        "mean_pct": t["mean_pct"],
        "wins": t["faster"],
        "max_jct_pct": t["p95_pct"],
        "max_passes": t["max_session_passes"],
        "max_total_wait_pct": wait,
        "worst_sid": t["worst_sid"],
        "worst_pct": t["worst_pct"],
        "slower25": t["slower25"],
        "bounded": bounded,
        "fair": fair,
        "speed": speed,
        "joint": speed and fair,
        "vs_set_pct": pct(t["mean_s"], totals["q-set"]["mean_s"])
        if "q-set" in totals
        else None,
    }


def shared_prefix(folder, case):
    """Common admission/actual-hit path, before any different choice is observed."""
    seq = []
    for arm in ("q-depth", "q-agent"):
        snap = json.loads((folder / case / f"{arm}.json").read_text())
        origin = snap["enqueue"][0][1]
        seq.append([(rid(k), h, (t - origin) / 1e9) for k, t, h, _ in snap["admit"]])
    for i, (base, candidate) in enumerate(zip(*seq, strict=True), 1):
        if base[:2] != candidate[:2]:
            break
        yield {
            "case": case,
            "rank": i,
            "rid": base[0],
            "hit": base[1],
            "depth_s": base[2],
            "agent_s": candidate[2],
            "diff_s": candidate[2] - base[2],
        }


def report(out, paths):
    hashes = {}
    tables = defaultdict(list)
    for phase, run in zip(PHASES, paths, strict=True):
        trial = PHASES[phase][2]
        for totals, pairs, calls, old in measure(
            run, trial, hashes, batch=matrix(phase)
        ):
            metrics(totals, pairs, calls)
            tables["set_decisions"].extend(old)
            if "q-agent" in totals:
                check = gates(totals)
                print(check)
                tables["checks"].append(check)
                tables["common_prefix"].extend(shared_prefix(run, check["case"]))
                snap = json.loads((run / check["case"] / "q-agent.json").read_text())
                rows = [r for r in calls if r["arm"] == "q-agent"]
                log = list(decisions(snap, rows, PAGES[trial] * 16))
                tables["decisions"].extend(log)
                totals["q-agent"].update(
                    {
                        k: sum(r[k] for r in log)
                        for k in ("credit", "release", "truncated", "cold_blocking")
                    }
                )
            tables["summary"].extend(totals.values())
            tables["sessions"].extend(pairs)
            tables["requests"].extend(calls)
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        save(out / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("paths", type=Path, nargs=len(PHASES), help="discover, test, repeat")
    a = p.parse_args()
    report(a.out, a.paths)
