"""Reduce real chained input IDs to prefix lengths and future labels, not text or IDs."""

import argparse
import csv
import gzip
import hashlib
import io
from bisect import bisect_left, insort
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from pathlib import Path

REV = "f65ece8f88f53e3d4e86766b565b8bc3f79344b1"
BASE = f"https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace/resolve/{REV}/release"
WEEKS = {
    "2026-06-14_2026-06-20": (
        "train",
        "1e3ee32ffe76fce288ea4b71c79fd6af34c97c7dc9bef3050269276ae370576f",
    ),
    "2026-06-21_2026-06-27": (
        "train",
        "82e639ac17c4560e05c5f4cbc4b24cad9fb8f006c5f8b8a79fff1f8fcf27d4a8",
    ),
    "2026-06-28_2026-07-04": (
        "train",
        "d146b14e3353a675b0c9427ee013df5fd022370ce57649df29ee2e8c7bb72efc",
    ),
    "2026-07-05_2026-07-11": (
        "buffer",
        "502b4635f3d9b87b42523c181c0dcef4e91f918b8c104cc628e79bd42affaa20",
    ),
    "2026-07-12_2026-07-18": (
        "A",
        "b479e68289f78cc184c650996d0d7cbc07fa5169a5ccc6a6dc8939d2e536b024",
    ),
    "2026-07-19_2026-07-25": (
        "B",
        "764616d813311357fd19cc99ecd2e167fcbf14132f9fa8fbfcb1fc19595ccef9",
    ),
}
HOUR = 3_600_000
WIDTH = 8
FIELDS = (
    "sid",
    "k",
    "start",
    "end",
    "pages",
    "shared",
    "past",
    "future",
    "within",
    "session_ms",
    "any_ms",
    "full_ms",
    "same",
    "provider",
    "proxy",
)


@dataclass(slots=True)
class Request:
    start: int
    end: int
    model: str
    provider: str
    prompt: int
    output: int
    keys: bytes

    @property
    def pages(self):
        return len(self.keys) // WIDTH


def lcp(a, b):
    """Count consecutive equal int64 IDs. No reliance on sorted hash values."""
    n = min(len(a), len(b)) // WIDTH
    if a.startswith(b) or b.startswith(a):
        return n
    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[: mid * WIDTH] == b[: mid * WIDTH]:
            lo = mid
        else:
            hi = mid
    return lo


def best(history, keys):
    # In lexical order a longest prefix is always adjacent to the query.
    pos = bisect_left(history, keys)
    return max((lcp(keys, k) for k in history[max(0, pos - 1) : pos + 1]), default=0)


def coverage(calls, *, backward=False, limited=False):
    history = defaultdict(list)
    result = [0] * len(calls)
    last = len(calls) - 1
    for i in range(last, -1, -1) if backward else range(last + 1):
        c = calls[i]
        if limited:
            while last > i and calls[last].start > c.end + HOUR:
                expired = calls[last]
                bucket = history[expired.model]
                bucket.pop(bisect_left(bucket, expired.keys))
                last -= 1
        bucket = history[c.model]
        result[i] = best(bucket, c.keys)
        insort(bucket, c.keys)
    return result


def derive(sid, calls):
    past = coverage(calls)
    future = coverage(calls, backward=True)
    within = coverage(calls, backward=True, limited=True)

    def delay(i, length):
        if not length or future[i] < length:
            return -1
        c = calls[i]
        prefix = c.keys[: length * WIDTH]
        return next(
            calls[j].start - c.end
            for j in range(i + 1, len(calls))
            if c.model == calls[j].model and calls[j].keys.startswith(prefix)
        )

    for i, c in enumerate(calls):
        prev = calls[i - 1] if i else None
        same = int(prev is not None and c.model == prev.model)
        shared = lcp(prev.keys, c.keys) if same else 0
        proxy = -1
        if prev and min(prev.prompt, prev.output, c.prompt, c.output) > 0:
            q = max(16, (c.prompt + 15) // 16)
            kv = max(16, (prev.prompt + 15) // 16) + (prev.output + 15) // 16 - 1
            proxy = int(same and q > kv // 16 * 16)
        next_ms = calls[i + 1].start - c.end if i + 1 < len(calls) else -1

        any_ms = delay(i, 1)
        full_ms = delay(i, c.pages)
        if (0 <= any_ms <= HOUR) != (within[i] > 0) or (0 <= full_ms <= HOUR) != (
            within[i] == c.pages > 0
        ):
            raise ValueError("Inconsistent one-hour labels")
        yield (
            sid,
            i,
            c.start,
            c.end,
            c.pages,
            shared,
            past[i],
            future[i],
            within[i],
            next_ms,
            any_ms,
            full_ms,
            same,
            int(bool(prev and c.provider == prev.provider)),
            proxy,
        )


def rows(path, origin):
    import pyarrow.parquet as pq

    cols = [
        "session_id",
        "step",
        "start_ms",
        "end_ms",
        "model",
        "provider",
        "prompt_tokens",
        "completion_tokens",
        "block_ids",
    ]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=cols):
        ids = batch.column(len(cols) - 1)
        arr = ids.values.to_numpy(zero_copy_only=True)
        offsets = ids.offsets.to_numpy()
        metadata = [batch.column(i).to_pylist() for i in range(len(cols) - 1)]
        for n, (sid, k, a, b, m, p, q, y) in enumerate(zip(*metadata, strict=True)):
            keys = arr[offsets[n] : offsets[n + 1]].tobytes()
            if b <= a or not m or len(keys) % WIDTH:
                raise ValueError("Invalid request")
            yield sid, k, Request(a - origin, b - origin, m, p, q, y, keys)


def prepare(folder, output):
    output.mkdir(exist_ok=False)
    seen = set()
    stats = []
    for week, (split, expected) in WEEKS.items():
        if split == "buffer":
            continue
        path = folder / f"{week}.parquet"
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for data in iter(lambda: f.read(2**20), b""):
                digest.update(data)
        if digest.hexdigest() != expected:
            raise ValueError(f"Bad partition: {week}")
        origin = (date.fromisoformat(week[:10]) - date(1970, 1, 1)).days * 24 * HOUR
        n = serial = zero = 0
        print(week, split, flush=True)
        dest = output / f"{week}.csv.gz"
        with (
            gzip.GzipFile(
                filename=str(dest), mode="xb", mtime=0, compresslevel=6
            ) as raw,
            io.TextIOWrapper(raw, newline="") as f,
        ):
            out = csv.writer(f, lineterminator="\n")
            out.writerow(FIELDS)
            for sid, (key, items) in enumerate(
                groupby(rows(path, origin), lambda r: r[0])
            ):
                if key in seen:
                    raise ValueError("Duplicate or noncontiguous session")
                seen.add(key)
                calls = []
                for _, k, c in items:
                    if k != len(calls):
                        raise ValueError("Step mismatch")
                    if k and calls[-1].end > c.start:
                        serial += 1
                        c.end += calls[-1].end - c.start
                        c.start = calls[-1].end
                    calls.append(c)
                    n += 1
                    zero += int(not c.pages)
                out.writerows(derive(sid, calls))
        stats.append((week, split, sid + 1, n, serial, zero))
        print(stats[-1], flush=True)
    with (output / "partitions.csv").open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(("week", "split", "sessions", "calls", "serialized", "zero_pages"))
        out.writerows(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.download:
        import subprocess

        a.folder.mkdir(exist_ok=True)
        for week, (split, _) in WEEKS.items():
            path = a.folder / f"{week}.parquet"
            if split != "buffer" and not path.exists():
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        f"{BASE}/{week}/processed/requests.parquet",
                        "-o",
                        str(path),
                    ],
                    check=True,
                )
    prepare(a.folder, a.output)
