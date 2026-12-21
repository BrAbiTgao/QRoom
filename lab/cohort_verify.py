"""Offline integrity checks for P20 rankers and cold-only KV admission."""

from collections import defaultdict

from cohort_lane import GATES, RANKED, Feature, hold
from cohort_rank import ranker
from p11 import rid


def validate_gate(snap, rows, capacity):
    arm = snap["arm"]
    res = snap["resources"]
    mode = GATES[arm]
    facts = {rid(k): r for (k, *_), r in zip(snap["admit"], rows, strict=True)}
    arrivals = {rid(k): t for k, t, *_ in snap["enqueue"]}
    admissions = {rid(k): t for k, t, *_ in snap["admit"]}
    warm = [k for k, r in facts.items() if r["admit_hit"]]
    timeline = []
    for name, action in [
        ("preempt", "stop"),
        ("resumed", "add"),
        ("finishes", "finish"),
        ("trials", "trial"),
    ]:
        timeline.extend((t, action, rid(k), data) for k, t, *data in res[name])
    timeline.extend((t, "add", rid(k), ()) for k, t, *_ in snap["admit"])
    active = set()
    paused = set()
    accepted = {}
    checks = defaultdict(int)
    for now, action, key, data in sorted(timeline):
        if action == "add":
            if key in paused:
                paused.remove(key)
            elif key not in accepted or accepted.pop(key) != facts[key]["admit_hit"]:
                raise ValueError("Admission without a matching gate trial")
            if key in active:
                raise ValueError("Duplicate active request")
            active.add(key)
        elif action == "stop":
            active.remove(key)
            paused.add(key)
        elif action == "finish":
            if key in paused:
                paused.remove(key)
            else:
                active.remove(key)
        else:
            projected, n, hits, deferred = data
            if (
                not arrivals[key] <= now <= admissions[key]
                or hits % 16
                or not facts[key]["admit_hit"] <= hits <= snap["entry_tokens"][key]
            ):
                raise ValueError("Invalid gate timing or match")
            if n != len(active) or projected != sum(facts[k]["prompt"] for k in active):
                raise ValueError("Gate used an incorrect running set")
            expected = hold(mode, projected, n, facts[key]["prompt"], hits, capacity)
            if deferred != expected:
                raise ValueError("Gate choice mismatch")
            checks["gate_checks"] += 1
            checks["held"] += int(expected)
            checks["held_hits"] += int(expected and hits > 0)
            checks["held_empty"] += int(expected and not n)
            # Private idle histories can shrink, not grow. Final hits provide
            # a lower bound on other warm requests waiting when the loop stops.
            checks["cold_hold_with_warm"] += int(
                expected
                and not hits
                and any(arrivals[k] <= now < admissions[k] and k != key for k in warm)
            )
            accepted[key] = None if deferred else hits
    if (
        active
        or paused
        or accepted
        or checks["held"] != res["counts"].get("deferred", 0)
    ):
        raise ValueError("Gate ledger did not drain")
    if checks["held_empty"] or (mode.startswith("cold") and checks["held_hits"]):
        raise ValueError("Gate broke progress or delayed a hit")
    return dict(checks)


def validate_rank(snap, rows):
    choose = ranker(RANKED[snap["arm"]])
    ledger = {rid(k): t for k, t, *_ in snap["enqueue"]}
    info = {rid(k): r for (k, *_), r in zip(snap["admit"], rows, strict=True)}
    completed = {rid(k): t for k, t, _ in snap["resources"]["finishes"]}
    by_session = {(r["sid"], r["call"]): k for k, r in info.items()}
    first = {s: ledger[k] for (s, t), k in by_session.items() if t == 0}
    records = {rid(k): (ts, view, pos) for k, ts, view, pos in snap["decisions"]}
    if len(records) != len(snap["decisions"]):
        raise ValueError("Duplicate rank records")
    for key, at, hit, _ in snap["admit"]:
        key = rid(key)
        if key in records:
            now, view, pos = records.pop(key)
            ids = [k for k, t in ledger.items() if t <= now][:32]
            if not ledger[key] <= now <= at or ids[pos] != key or len(view) != len(ids):
                raise ValueError("Rank window mismatch")
            features = []
            for k, v in zip(ids, view, strict=True):
                s = info[k]["sid"]
                prior = [by_session[s, t] for t in range(info[k]["call"])]
                if any(completed[j] >= now for j in prior):
                    raise ValueError("An unfinished output entered ranking")
                history = [[info[j]["prompt"], info[j]["output"]] for j in prior]
                if (
                    v != [info[k]["prompt"], v[1], history, first[s] / 1e6]
                    or v[1] % 16
                    or not info[k]["admit_hit"] <= v[1] <= snap["entry_tokens"][k]
                ):
                    raise ValueError("Rank feature or history mismatch")
                features.append(Feature(v[0], v[1], tuple(map(tuple, history)), v[3]))
            if pos != choose(features, None) or view[pos][1] != hit:
                raise ValueError("Rank policy mismatch")
        elif key != next(iter(ledger)):
            raise ValueError("Untracked promotion")
        del ledger[key]
    if ledger or records:
        raise ValueError("Extra rank events")
    return len(snap["decisions"])
