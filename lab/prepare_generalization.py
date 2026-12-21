"""Extract only lengths and relative times. Never persist messages or user metadata."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import duckdb
from tokenizers import Tokenizer

LAB = Path(__file__).resolve().parent
HASHES = {
    "swe.json": "670f1ae8325fd70aac6ae6bdf4b03bbbd740d6ac8f2b49d8a02daaee3193fbc3",
    "wild.parquet": "26f20268b34238aa38fe898eed618232c1f6be52371ea398e1bbd983f15c1882",
}


def swe(path):
    data = json.loads(path.read_bytes())
    used = set()
    for name in ("lengths.csv", "holdout.csv"):
        with (LAB / name).open() as f:
            used.update(int(r["trajectory"]) for r in csv.DictReader(f))
    if len(data) != 610 or len(used) != 256:
        raise ValueError("Original partition drift")
    for idx, row in enumerate(data):
        if idx not in used:
            msgs = row["conversations"]
            if [m["from"] for m in msgs] != ["human", "gpt"] * (len(msgs) // 2):
                raise ValueError(f"Malformed SWE trajectory {idx}")
            yield idx, [m["value"] for m in msgs], [None] * (len(msgs) // 2)


def wild(path):
    # No user timestamps in shard 0; use assistant timestamps as event proxies.
    # Select by the first event, not conversation completion. Deduplicate by hash.
    with duckdb.connect(config={"threads": 3}) as db:
        result = db.execute(
            """
        WITH ids AS (
           SELECT file_row_number AS idx, epoch_ms(conversation[2].timestamp) AS first_ms
           FROM read_parquet(?, file_row_number=true)
           QUALIFY row_number() OVER(PARTITION BY conversation_hash ORDER BY file_row_number)=1
           ORDER BY first_ms, idx LIMIT 4096
        )
        SELECT idx, turn, list_transform(conversation, m->m.role),
               list_transform(conversation, m->m.content),
               list_transform(conversation, m->epoch_ms(m.timestamp))
        FROM read_parquet(?,file_row_number=true) JOIN ids ON file_row_number=idx
        ORDER BY first_ms,idx
        """,
            [str(path), str(path)],
        )
        first = None
        while (row := result.fetchone()) is not None:
            idx, turn, roles, text, ts = row
            if roles != ["user", "assistant"] * turn or any(
                t is None for t in ts[1::2]
            ):
                raise ValueError(f"Malformed WildChat trajectory {idx}")
            if first is None:
                first = ts[1]
            yield idx, text, [t - first for t in ts[1::2]]


def prepare(folder, tokenizer, output):
    for name, digest in HASHES.items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"File hash mismatch: {name}")
    encoder = Tokenizer.from_file(str(tokenizer))
    rows = []
    for source, stream in [
        ("wild", wild(folder / "wild.parquet")),
        ("swe", swe(folder / "swe.json")),
    ]:
        for i, (idx, text, ms) in enumerate(stream):
            sizes = [
                len(e.ids)
                for e in encoder.encode_batch(
                    [x or "" for x in text], add_special_tokens=False
                )
            ]
            for k, (x, y, at) in enumerate(
                zip(sizes[::2], sizes[1::2], ms, strict=True)
            ):
                rows.append((source, idx, k, x, y, at))
            if i % 100 == 0:
                print(source, i, flush=True)
    with output.open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ("source", "trajectory", "turn", "input_delta", "output", "observed_ms")
        )
        out.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.folder, args.tokenizer, args.output)
