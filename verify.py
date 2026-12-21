"""Rebuild the P18-P21 GPU reports on CPU without modifying the archive."""

import csv
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

LAB = Path(__file__).resolve().parent / "lab"
RUNS = LAB / "runs"
SCANS = [RUNS / ("p18-" + s) for s in ("g4", "g8", "g16", "g32", "g6", "b4096", "v12")]
PHASES = (
    ("development", "p20-g", "p20-report"),
    ("ranking", "p20-ranking", "p20-ranking-report"),
    ("hold", "p21-hold", "p21-report"),
)


def run(script, *args):
    subprocess.run(
        [sys.executable, "-B", script, *args],
        cwd=LAB,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
        check=True,
    )


def verify(out):
    for entry in (LAB / "P21-freeze.sha256").read_text().splitlines():
        digest, name = entry.split(maxsplit=1)
        if hashlib.sha256((LAB / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {name}")

    reports = [out / "p18-report"]
    run("cohort_report.py", reports[0], *SCANS)
    inputs = [RUNS / "p18-aa", *SCANS]
    for phase, source, report in PHASES:
        inputs.append(RUNS / source)
        reports.append(out / report)
        run("room_report.py", phase, inputs[-1], reports[-1])
    hold = out / "p21-report"
    run("cohort_audit.py", hold / "audit.csv", *inputs)
    run("cohort_origin.py", hold / "origin.csv", *reports)

    checked = 0
    for folder in reports:
        archived = RUNS / folder.name
        if {p.name for p in folder.glob("*.csv")} != {p.name for p in archived.glob("*.csv")}:
            raise ValueError(f"Different tables: {folder.name}")
        for table in folder.glob("*.csv"):
            if table.read_bytes() != (archived / table.name).read_bytes():
                raise ValueError(f"Different results: {folder.name}/{table.name}")
            checked += 1
    print(f"P21 freeze OK; {checked} CSV files match byte for byte.")

    # Weight each order equally. Exclude G0 (warmup) and J (14 agents).
    with (hold / "summary.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    print("P21 H1/H2/I1/I2:       return TTFT | lost tokens | mean JCT")
    for arm in ("q-depth", "q-fixed", "q-room"):
        group = [r for r in rows if r["arm"] == arm and r["group"] in ("H", "I")]
        if sorted(r["case"] for r in group) != ["H1", "H2", "I1", "I2"]:
            raise ValueError(f"Missing or duplicate observations: {arm}")
        ttft, lost, jct = (mean(float(r[k]) for r in group) for k in ("return_s", "lost", "mean_s"))
        print(f"{arm:20} {ttft:10.2f} s | {lost:11.0f} | {jct:7.2f} s")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        verify(Path(directory))
