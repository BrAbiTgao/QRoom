"""P19: fit on 06-03 only, then measure frozen predictions on 06-05.

NumPy is needed by this offline study, not by the scheduler. Never pass an
Example to the scheduler: only the prefix (prompt, history) is observable.
"""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np

from copilot_replay import save
from copilot_trace import read
from duration_model import COLD, RETURN, History, Model, estimate, features, predict

LAB = Path(__file__).resolve().parent
INPUTS = {
    "dev": "85d6bba238e9ae333a398a1ebbfee539fe3e69abdd8e32324b024ad8b14bea25",
    "test": "52cedc4022c34a9f987c9bd6a771e4314356b462165221275cc095133f877b49",
}
TUNE_HASH = "f57d5b0c9342c70eb0abadd0e24eebf62bf5e6643b36a88db6e803d56aeaf915"
DECODE_MS = 18.0
PREFILL_MS = 0.14
FOLDS = 5
PENALTY = 32.0
KINDS = ("mean", "size", "path", "hinge")


@dataclass(frozen=True)
class Example:
    sid: int
    prompt: int
    history: History
    output: int
    later_output: int
    later_inputs: int
    gap_ms: float

    def labels(self):
        return (
            self.output,
            self.later_output,
            self.later_inputs,
            int(self.later_output > 0),
        )

    def reusable(self):
        return ((sum(self.history[-1]) - 1) // 16) * 16 if self.history else 0


def examples(chain, sid):
    history = ()
    for i, (_, _, prompt, output, _, _) in enumerate(chain):
        later = chain[i + 1 :]
        pairs = list(zip(chain[i:-1], later, strict=True))
        yield Example(
            sid,
            prompt,
            history,
            output,
            sum(r[3] for r in later),
            sum(b[2] - a[2] - a[3] for a, b in pairs),
            sum(b[0] - b[1] - a[0] for a, b in pairs) / 1000,
        )
        history += ((prompt, output),)


def load(split):
    path = LAB / "runs/p17-input" / (split + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != INPUTS[split]:
        raise ValueError("Different P17 input")
    rows = [r for sid, chain in read(path).items() for r in examples(chain, sid)]
    return {
        "cold": [r for r in rows if not r.history],
        "return": [r for r in rows if r.history],
    }


def ridge(x, y):
    """L2 on standardized features. Fold scaling into the online intercept."""
    z = x[:, 1:]
    mu, sd = z.mean(axis=0), z.std(axis=0)
    sd[sd == 0] = 1
    z = (z - mu) / sd
    w = (
        np.linalg.solve(
            z.T @ z + PENALTY * np.eye(z.shape[1]), z.T @ (y - y.mean(axis=0))
        )
        / sd
    )
    return tuple(round(float(v), 10) for v in (y.mean() - mu @ w, *w))


def fit(rows, kind) -> Model:
    x = np.asarray([features(kind, r.prompt, r.history) for r in rows])
    y = np.asarray([r.labels() for r in rows], dtype=float)
    follow = y[:, 3] > 0
    return kind, (
        ridge(x, y[:, 0]),
        ridge(x[follow], y[follow, 1]),
        ridge(x[follow], y[follow, 2]),
        ridge(x, y[:, 3]),
    )


def forecasts(rows, model):
    return np.asarray([estimate(model, r.prompt, r.history) for r in rows])


def work(y):
    return DECODE_MS * (y[:, 0] + y[:, 1]) + PREFILL_MS * y[:, 2]


def ranking(sids, target, score, *, stratum=None, cross=False):
    """Concordance and leave-one-Agent-out values. Target ties are uninformative."""
    i, j = np.triu_indices(len(sids), 1)
    keep = (sids[i] != sids[j]) & (target[i] != target[j])
    if stratum is not None:
        keep &= (stratum[i] != stratum[j]) if cross else (stratum[i] == stratum[j])
    i, j = i[keep], j[keep]
    if not i.size:
        return 0, None, None
    signs = np.sign(target[i] - target[j]) * np.sign(score[i] - score[j])
    credit = (signs + 1) / 2
    _, ids = np.unique(sids, return_inverse=True)

    def involved(weights=None):
        return np.bincount(ids[i], weights, minlength=max(ids) + 1) + np.bincount(
            ids[j], weights, minlength=max(ids) + 1
        )

    denominator = len(i) - involved()
    jk = (
        (credit.sum() - involved(credit)) / denominator
        if np.all(denominator > 0)
        else None
    )
    return len(i), float(credit.mean()), jk


def cross_validate(rows, stage, kind):
    folds = []
    for fold in range(FOLDS):
        train = [r for r in rows if r.sid % FOLDS != fold]
        valid = [r for r in rows if r.sid % FOLDS == fold]
        y = np.asarray([r.labels() for r in valid], dtype=float)
        hat = forecasts(valid, fit(train, kind))
        ids = np.asarray([r.sid for r in valid])
        metrics = {
            "current": ranking(ids, y[:, 0], hat[:, 0])[1],
            "remaining": ranking(ids, work(y), work(hat))[1],
        }
        if stage == "return":
            metrics["follow"] = ranking(ids, y[:, 3], hat[:, 3])[1]
        folds.append(
            {
                "stage": stage,
                "kind": kind,
                "fold": fold,
                "rows": len(valid),
                **metrics,
                "score": mean(metrics.values()),
            }
        )
    return folds


def select(groups, out):
    scores, models = [], {}
    for stage, rows in groups.items():
        kinds = KINDS if stage == "return" else ("mean", "size", "hinge")
        avg = {}
        for kind in kinds:
            f = cross_validate(rows, stage, kind)
            scores.extend(f)
            avg[kind] = mean(r["score"] for r in f)
        best = next(k for k in kinds if avg[k] >= max(avg.values()) - 0.005)
        models[stage] = fit(rows, best)
        print(stage, avg, best)
    save(out / "selection.csv", scores)
    return models


def bounds(score, jk):
    """Approximate 95% interval, deleting all calls of one Agent together."""
    if jk is None:
        return None, None
    se = np.sqrt((len(jk) - 1) * np.var(jk))
    return float(score - 1.96 * se), float(score + 1.96 * se)


def volumes(y):
    return {
        "current": y[:, 0],
        "later_output": y[:, 1],
        "later_inputs": y[:, 2],
        "follow": y[:, 3],
        "remaining_output": y[:, 0] + y[:, 1],
        "remaining_work_ms": work(y),
    }


def errors(ids, stage, method, y, hat):
    truth = volumes(y)
    for key, est in volumes(hat).items():
        actual = truth[key]
        pairs, index, jk = ranking(ids, actual, est)
        lo, hi = bounds(index, jk)
        mse = np.mean((est - actual) ** 2)
        yield {
            "stage": stage,
            "method": method,
            "target": key,
            "n": len(y),
            "mean": float(actual.mean()),
            "predicted": float(est.mean()),
            "mae": float(np.abs(est - actual).mean()),
            "rmse": float(np.sqrt(mse)),
            "brier": float(mse) if key == "follow" else None,
            "pairs": pairs,
            "concordance": index,
            "low": lo,
            "high": hi,
        }


def calibration(stage, y, hat):
    truth = volumes(y)
    for key, est in volumes(hat).items():
        groups = (
            np.minimum((est * 5).astype(int), 4)
            if key == "follow"
            else np.searchsorted(np.quantile(est, [0.2, 0.4, 0.6, 0.8]), est)
        )
        for k in np.unique(groups):
            mask = groups == k
            yield {
                "stage": stage,
                "target": key,
                "bin": int(k),
                "n": int(mask.sum()),
                "predicted": float(est[mask].mean()),
                "actual": float(truth[key][mask].mean()),
            }


def service(rows, y, hat):
    """Independent-service proxy, not realized waits, preemptions or GPU JCT."""
    hit = np.asarray([r.reusable() for r in rows])
    prefill = PREFILL_MS * (np.asarray([r.prompt for r in rows]) - hit)
    current = prefill + DECODE_MS * y[:, 0]
    session = prefill + work(y)
    labels = {
        "request": current,
        "session": session,
        "session_gap": session + np.asarray([r.gap_ms for r in rows]),
    }
    scores = {
        "depth": -hit,
        "prefill": prefill,
        "length": prefill + DECODE_MS * hat[:, 0],
        "agent": prefill + work(hat),
        "oracle_length": current,
        "oracle_agent": session,
    }
    return labels, scores


def contests(ids, stage, labels, scores, *, stratum=None, cross=False):
    for key, target in labels.items():
        ref = "prefill" if key == "request" else "length"
        _, base, base_jk = ranking(
            ids, target, scores[ref], stratum=stratum, cross=cross
        )
        for method, score in scores.items():
            n, index, jk = ranking(ids, target, score, stratum=stratum, cross=cross)
            lo, hi = bounds(index, jk)
            diff = index - base
            dlo, dhi = bounds(diff, jk - base_jk)
            yield {
                "stage": stage,
                "target": key,
                "method": method,
                "pairs": n,
                "concordance": index,
                "low": lo,
                "high": hi,
                "vs": ref,
                "diff": diff,
                "diff_low": dlo,
                "diff_high": dhi,
            }


def timing(stage, rows):
    for r in rows:
        predict(r.prompt, r.history)
    samples = []
    for _ in range(11):
        t = perf_counter_ns()
        for _ in range(20):
            for r in rows:
                predict(r.prompt, r.history)
        samples.append((perf_counter_ns() - t) / (20 * len(rows)) / 1000)
    return {
        "stage": stage,
        "n": len(rows),
        "median_us": float(np.median(samples)),
        "min_us": min(samples),
        "max_us": max(samples),
    }


def evaluate(train, test, out):
    metrics, bins, comparisons, timings = [], [], [], []
    for stage, rows in test.items():
        ids = np.asarray([r.sid for r in rows])
        y = np.asarray([r.labels() for r in rows], dtype=float)
        hat = np.asarray([predict(r.prompt, r.history) for r in rows])
        level = forecasts(rows, fit(train[stage], "mean"))
        size = forecasts(rows, fit(train[stage], "size"))
        methods = {"mean": level, "size": size, "model": hat}
        if stage == "return":
            recent = level.copy()
            recent[:, 0] = [r.history[-1][1] for r in rows]
            methods["last"] = recent
        for name, est in methods.items():
            metrics.extend(errors(ids, stage, name, y, est))
        bins.extend(calibration(stage, y, hat))
        labels, scores = service(rows, y, hat)
        comparisons.extend(contests(ids, stage, labels, scores))
        # Concentrated histories help separate the cohort's 1,024-token filter
        # from information available even at similar accumulated output lengths.
        if stage == "return":
            prior = np.asarray([sum(n for _, n in r.history) // 128 for r in rows])
            comparisons.extend(
                contests(ids, "return_prior", labels, scores, stratum=prior)
            )
        timings.append(timing(stage, rows))
        print(stage, len(rows), timings[-1])
    for name, table in (
        ("metrics", metrics),
        ("calibration", bins),
        ("ranking", comparisons),
        ("timing", timings),
    ):
        save(out / f"{name}.csv", table)


def segment(stage, name, ids, y, hat, target, score, mask):
    return {
        "stage": stage,
        "segment": name,
        "agents": len(np.unique(ids[mask])),
        "calls": int(mask.sum()),
        "actual_output": float(y[mask, 0].mean()),
        "forecast_output": float(hat[mask, 0].mean()),
        "follow_zero": int((hat[mask, 3] == 0).sum()),
        "follow_zero_continued": int(((hat[mask, 3] == 0) & (y[mask, 3] > 0)).sum()),
        "actual_session_gap_ms": float(target[mask].mean()),
        "forecast_session_ms": float(score[mask].mean()),
    }


def transfer(train, out):
    """Tune only. Total-output strata are offline labels, never online features."""
    path = LAB / "runs/p19-input/tune.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TUNE_HASH:
        raise ValueError("Different P19 tuning input")
    chains = read(path)
    long_agents = {sid for sid, c in chains.items() if sum(r[3] for r in c) > 1024}
    all_rows = [r for sid, c in chains.items() for r in examples(c, sid)]
    metrics, comparisons, segments = [], [], []
    for stage in ("cold", "return"):
        rows = [r for r in all_rows if bool(r.history) == (stage == "return")]
        ids = np.asarray([r.sid for r in rows])
        y = np.asarray([r.labels() for r in rows], dtype=float)
        hat = np.asarray([predict(r.prompt, r.history) for r in rows])
        level = forecasts(rows, fit(train[stage], "mean"))
        labels, scores = service(rows, y, hat)
        target = labels["session_gap"]
        long = np.asarray([r.sid in long_agents for r in rows])
        groups = {"all": np.ones(len(rows), dtype=bool), "short": ~long, "long": long}
        slices = {}
        if stage == "return":
            delta = np.asarray([r.prompt - sum(r.history[-1]) for r in rows])
            last = np.asarray([r.history[-1][1] for r in rows])
            prior = np.asarray([sum(o for _, o in r.history) for r in rows])
            scores.update(delta=delta, relative_delta=delta / last)
            slices = {
                "prior_ge_1024": prior >= 1024,
                "output_floor": hat[:, 0] <= 1,
                "delta_le_128": delta <= 128,
                "delta_gt_2048": delta > 2048,
            }
        for name, mask in {**groups, **slices}.items():
            segments.append(
                segment(stage, name, ids, y, hat, target, scores["agent"], mask)
            )
        for name, mask in groups.items():
            for method, est in (("mean", level), ("model", hat)):
                metrics.extend(
                    {"split": name, **r}
                    for r in errors(ids[mask], stage, method, y[mask], est[mask])
                )
            part = {k: v[mask] for k, v in scores.items()}
            results = contests(ids[mask], stage, {"session_gap": target[mask]}, part)
            comparisons.extend({"split": name, **r} for r in results)
        across = contests(
            ids, stage, {"session_gap": target}, scores, stratum=long, cross=True
        )
        comparisons.extend({"split": "cross", **r} for r in across)
        print(stage, len(rows), flush=True)
    save(out / "segments.csv", segments)
    save(out / "metrics.csv", metrics)
    save(out / "ranking.csv", comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("fit", "evaluate", "transfer"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False)
    dev = load("dev")
    models = select(dev, args.out)
    if args.mode == "fit":
        for stage, model in models.items():
            print(stage.upper() + ": Model =", repr(model))
    elif models != {"cold": COLD, "return": RETURN}:
        raise ValueError("Frozen coefficients do not reproduce")
    elif args.mode == "transfer":
        transfer(dev, args.out)
    else:
        evaluate(dev, load("test"), args.out)
