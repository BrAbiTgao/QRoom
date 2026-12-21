"""One local vLLM service at a time. Stop the study on failed validation."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from eviction import RA_CLOCKS, RA_WINDOW_MS
from feedback import WINDOWS, normalized

LAB = Path(__file__).resolve().parent
PY = Path(os.environ.get("VLLM_ENV", LAB.parent / ".venv")) / "bin/python"
PORT = int(os.environ.get("PORT", "18056"))
GPU = os.environ.get("GPU", "3")


def start(run, env, log):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    return subprocess.Popen(
        ["bash", LAB / "serve.sh", run],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )


def ready(proc):
    for _ in range(360):
        if proc.poll() is not None:
            raise RuntimeError("Server startup failed; check launch log")
        try:
            with urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("Server not ready after 360 probes")


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)


def interrupted(signum, frame):
    # The server has its own process group. Unwind sample() and stop it
    # even if the launcher receives SIGTERM during a client subprocess.
    raise SystemExit(128 + signum)


def client(run, case, *args):
    subprocess.run(
        [PY, LAB / "traffic.py", run, case, "--port", str(PORT), *map(str, args)],
        check=True,
        timeout=900,
    )


def sample(args, policy):
    run = LAB / "runs" / f"{args.tag}-{policy}"
    scaled = policy in WINDOWS
    horizon = normalized(args.kv_blocks) if scaled else args.horizon
    clock = "allocation" if scaled else args.clock
    if policy in RA_CLOCKS:
        horizon, clock = RA_WINDOW_MS, RA_CLOCKS[policy]
    conf = {
        "APC_POLICY": policy,
        "TRACE": str(int(args.profile in ("diag", "serial"))),
        "KV_BLOCKS": str(args.kv_blocks),
        "AGE_HORIZON": str(horizon),
        "AGE_CLOCK": clock,
        "XI": str(args.xi),
        "QHAT": str(args.qhat),
        "QUANTUM": str(args.quantum),
        "BUDGET": str(args.batch),
        "GPU": GPU,
        "PORT": str(PORT),
    }
    print(time.strftime("%H:%M:%S"), run, conf, flush=True)
    with run.with_suffix(".log").open("x") as log:
        proc = start(run, dict(os.environ, **conf), log)
        monitor = None
        try:
            ready(proc)
            with (run / "config.json").open("x") as f:
                json.dump(
                    dict(
                        conf, seed=args.seed, profile=args.profile, offset=args.offset
                    ),
                    f,
                    indent=2,
                )
            # Line buffering keeps samples even when the monitor is terminated.
            with (run / "gpu.csv").open("x") as samples:
                monitor = subprocess.Popen(
                    [
                        "stdbuf",
                        "-oL",
                        "nvidia-smi",
                        "-i",
                        GPU,
                        "--loop=5",
                        "--format=csv",
                        "--query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu",
                    ],
                    stdout=samples,
                )
            fixed = ("--fixed",) if args.profile == "paced" else ()
            client(run, "warm", "--sessions", 2, "--initial", 512, "--turns", 2, *fixed)
            if args.profile in ("diag", "serial"):
                if args.profile == "serial":
                    for phase, sessions in (("fit", 8), ("knee", 16), ("pressure", 24)):
                        client(run, phase, "--sessions", sessions)
                else:
                    subprocess.run(
                        ["bash", LAB / "bench.sh", run], check=True, timeout=1200
                    )
                subprocess.run(
                    [
                        sys.executable,
                        LAB / "analyze.py",
                        run,
                        "--output",
                        run / "joined.csv",
                    ],
                    check=True,
                )
            else:
                shared = ("--seed", args.seed)
                # A continuous stream with no completion signals between phases.
                if args.profile == "paced":
                    client(run, "idle", "--sessions", 8, "--turns", 1, *fixed, *shared)
                    pacing = ("--paced", "--fixed")
                else:
                    client(run, "knee", "--sessions", 16, *shared)
                    client(run, "mixed", "--sessions", 18, "--concurrency", 4, *shared)
                    pacing = ("--concurrency", 4)
                client(
                    run,
                    "trace",
                    "--sessions",
                    32,
                    "--turns",
                    9,
                    *pacing,
                    "--lengths",
                    LAB / "holdout.csv",
                    "--offset",
                    args.offset,
                    *shared,
                )
        finally:
            try:
                if monitor is not None:
                    monitor.terminate()
                    monitor.wait(timeout=15)
            finally:
                stop(proc)
    log_text = run.with_suffix(".log").read_text()
    if "APC fallback:" in log_text:
        raise RuntimeError("Policy fallback; do not compare this launch")
    if (
        (policy.startswith("age-") or scaled or policy in RA_CLOCKS)
        and f"APC age enabled: {policy} H={conf['AGE_HORIZON']} clock={conf['AGE_CLOCK']}"
        not in log_text
    ):
        raise RuntimeError("Age tier not installed")
    if scaled and not (run / "feedback.csv").stat().st_size:
        raise RuntimeError("Missing return observations")
    for path in run.glob("*.jsonl"):
        if path.name != "engine.jsonl":
            with path.open() as f:
                if any(json.loads(line)["api_hit"] is None for line in f):
                    raise RuntimeError("Missing API cache metrics")
    (run / "complete").touch(exist_ok=False)
    print(time.strftime("%H:%M:%S"), "finished", run, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument(
        "policies",
        nargs="+",
        choices=(
            "lru",
            "rr",
            "rr-reset",
            "tlru",
            "age-tlru",
            "age-rr",
            *WINDOWS,
            *RA_CLOCKS,
        ),
    )
    p.add_argument(
        "--profile", choices=("diag", "serial", "timing", "paced"), default="diag"
    )
    p.add_argument(
        "--clock",
        choices=("request", "time", "allocation", "eviction"),
        default="request",
    )
    p.add_argument(
        "--horizon", type=int, help="Age threshold: ms, releases or physical blocks"
    )
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--kv-blocks", type=int, default=8191, help="Usable Qwen3-4B pages")
    p.add_argument("--xi", type=int, default=2048)
    p.add_argument("--qhat", type=int, default=144)
    p.add_argument("--quantum", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()
    if any(name in RA_CLOCKS for name in args.policies) and (
        args.horizon is not None or (args.xi, args.qhat) != (2048, 144)
    ):
        p.error("RA-TLRU V1 has a frozen window and requires xi=2048, qhat=144")
    if args.horizon is not None and any(name in WINDOWS for name in args.policies):
        p.error("Normalized policies derive their initial horizon from pool capacity")
    if args.clock != "request" and (
        args.horizon is None
        or any(not name.startswith("age-") for name in args.policies)
    ):
        p.error("Alternative clocks require an explicit horizon and tiered policies")
    if args.horizon is None:
        args.horizon = 16
    if (
        not 2048 <= args.kv_blocks <= 12287
        or args.batch < 16
        or args.quantum <= 0
        or args.quantum % 16
        or min(args.xi, args.qhat, args.horizon) < 0
    ):
        p.error("Invalid token budget, quantum or prompt estimate")
    if (
        not args.tag.replace("-", "").isalnum()
        or args.offset < 0
        or (args.profile in ("diag", "serial") and (args.seed != 42 or args.offset))
    ):
        p.error(
            "Use a unique alphanumeric tag. The diagnostic inputs have fixed seeds."
        )
    (LAB / "runs").mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, interrupted)
    for policy in args.policies:
        sample(args, policy)


if __name__ == "__main__":
    main()
