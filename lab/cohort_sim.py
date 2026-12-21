"""P18/P19: stepped CPU replay for private, append-only, serial Agent traces."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import isfinite
from typing import NamedTuple

from agent_lane import choose
from working_lane import LIMIT, rank

PAGE = 16
WINDOW = 32
PACE_THRESHOLD = 2048


class Candidate(NamedTuple):
    prompt: int
    hits: int
    age_ms: float
    passes: int
    total_passes: int
    past_wait_ms: float
    history: tuple[tuple[int, int], ...]
    future: tuple[tuple[int, int, int], ...] | None
    first_ms: float | None = None


class State(NamedTuple):
    now_ms: float
    active: int
    running: int
    slots: int
    capacity: int
    budget: int
    remaining: int
    streak: int
    free: int


def _aligned(length):
    return (length + PAGE - 1) // PAGE * PAGE


@dataclass(slots=True, eq=False)
class _Call:
    agent: int
    call: int
    rank: int
    at: float
    prompt: int
    output: int
    prior: int
    entry_hit: int
    passes: int = 0
    computed: int = 0
    generated: int = 0
    first: float = 0
    admit: float = 0
    admit_rank: int = 0
    hit: int = 0
    paused: float = 0
    resume_wait: float = 0
    replays: int = 0
    preemptions: int = 0


class _Pages:
    """All counts in tokens. Pinned pages include a possibly incomplete tail."""

    def __init__(self, capacity, protect):
        self.free = capacity
        self.protect = protect
        self.pending = set()
        self.idle = {}
        self.cached = 0
        self.dirty = False
        self.evicted = self.queued_evicted = 0

    def claim(self, amount):
        self.free -= amount
        if self.free < 0:
            raise ValueError("Pinned KV overflow")
        while self.cached > self.free:
            victim = next(iter(self.idle))
            if self.protect and victim in self.pending:
                victim = next((i for i in self.idle if i not in self.pending), victim)
            size = min(self.cached - self.free, self.idle[victim])
            self.idle[victim] -= size
            if not self.idle[victim]:
                del self.idle[victim]
            self.cached -= size
            self.evicted += size
            if victim in self.pending:
                self.queued_evicted += size
                self.dirty = True

    def release(self, r):
        length = r.computed // PAGE * PAGE
        self.free += _aligned(r.computed)
        if length:
            self.idle[r.agent] = length
            self.cached += length


def _choose(policy, view, state):
    if callable(policy):
        pos = policy(view, state)
        if not isinstance(pos, int) or not 0 <= pos < len(view):
            raise ValueError("Invalid admission choice")
        return pos
    if policy == "q-pace":
        if state.streak >= 2 or view[0].prompt - view[0].hits <= PACE_THRESHOLD:
            return 0
        for i, v in enumerate(view):
            if v.hits and v.prompt - v.hits <= PACE_THRESHOLD:
                return i
            if v.passes >= LIMIT:
                break
        return 0
    pressure = (state.active + sum(v.prompt for v in view)) / state.capacity
    if policy == "q-set":
        options = []
        for v in view:
            options.append((v.prompt, v.hits, v.age_ms, v.passes))
            if v.passes >= LIMIT:
                break
        return rank(options, pressure)
    options = []
    for v in view:
        options.append(
            (
                v.prompt,
                v.hits,
                round(v.age_ms * 1e6),
                v.passes,
                round(v.past_wait_ms * 1e6),
                v.total_passes - v.passes,
            )
        )
        if v.total_passes >= LIMIT:
            break
    return choose(options, pressure, state.streak, "q-agent")


def replay(
    plan,
    policy="q-depth",
    *,
    slots=4,
    budget=2048,
    capacity=8191 * 16,
    latency=18.0,
    prefill=0.14,
    eviction="q-lru",
    oracle=False,
    defer=None,
):
    """Replay (delay_ms, append_tokens, output_tokens) chains, without a length oracle.

    Callable policies return an index into a tuple of Candidate records. Only
    oracle=True makes per-request future lengths visible, for offline controls.
    defer(candidate, state) may close new admissions for the step, unless the
    engine would idle. It runs before each new full-ISL check, not on resumes.
    Results use seconds (except *_ms), and capacity/free/evictions use tokens.
    """
    if eviction not in ("lru", "q-lru") or (
        not callable(policy)
        and policy not in ("fcfs", "q-depth", "q-pace", "q-set", "q-agent")
    ):
        raise ValueError("Unsupported policy or eviction")
    if (
        not all(isinstance(n, int) and n > 0 for n in (slots, budget, capacity))
        or not isfinite(latency)
        or latency <= 0
        or not isfinite(prefill)
        or prefill < 0
        or capacity % PAGE
    ):
        raise ValueError("Positive resources and a whole number of KV pages required")
    if not plan or not all(plan):
        raise ValueError("Empty workload or session")
    for chain in plan:
        length = 0
        for delay, delta, out in chain:
            length += delta + out
            if (
                not isfinite(delay)
                or delay < 0
                or not isinstance(delta, int)
                or not isinstance(out, int)
                or min(delta, out) <= 0
                or length - 1 > capacity
            ):
                raise ValueError("Invalid or individually infeasible call")
    events = [(chain[0][0], i, 0, 0) for i, chain in enumerate(plan)]
    heapify(events)
    pages = _Pages(capacity, eviction == "q-lru")
    tasks = [
        {
            "agent": i,
            "calls": len(chain),
            "queue_s": 0.0,
            "passes": 0,
            "lost": 0,
            "preemptions": 0,
            "preempt_recompute": 0,
            "peak_passes": 0,
        }
        for i, chain in enumerate(plan)
    ]
    histories = [() for _ in plan]
    waiting, paused, running = [], [], []
    enqueue, order, requests = [], [], []
    now = origin = events[0][0]
    streak = promoted = opportunities = steps = preemptions = 0
    slot_blocks = budget_blocks = kv_blocks = fit_behind = 0
    deferred_steps = defer_checks = defer_requests = 0
    peak_running = running_sum = computed_tokens = 0

    def candidate(x):
        return Candidate(
            x.prompt,
            pages.idle.get(x.agent, 0),
            now - x.at,
            x.passes,
            tasks[x.agent]["passes"] + x.passes,
            tasks[x.agent]["queue_s"] * 1000,
            histories[x.agent],
            tuple(plan[x.agent][x.call :]) if oracle else None,
            plan[x.agent][0][0],
        )

    def state():
        return State(
            now,
            sum(x.prompt for x in running),
            len(running),
            slots,
            capacity,
            budget,
            left,
            streak,
            pages.free,
        )

    while events or waiting or paused or running:
        if not running and not waiting and not paused:
            now = max(now, events[0][0])
        while events and events[0][0] <= now:
            at, i, t, old = heappop(events)
            _, delta, out = plan[i][t]
            enqueue.append((i, t))
            waiting.append(
                _Call(
                    i,
                    t,
                    len(enqueue),
                    at,
                    old + delta,
                    out,
                    max(0, old - 1) // PAGE * PAGE,
                    pages.idle.get(i, 0),
                )
            )
            pages.pending.add(i)
            pages.dirty = True

        # Running decode or chunked prefill first. A full-ISL check at admission
        # is not a reservation of future decode growth.
        left = budget
        preempted = False
        index = 0
        while index < len(running) and left:
            r = running[index]
            rem = r.prompt + r.generated - r.computed
            if rem == 1:
                take = 1
                extra = PAGE if r.computed % PAGE == 0 else 0
            else:
                take = min(left, rem)
                extra = _aligned(r.computed + take) - _aligned(r.computed)
            while extra > pages.free:
                victim = running.pop()
                pages.release(victim)
                victim.paused = now
                victim.preemptions += 1
                paused.insert(0, victim)
                # WaitingPolicy protects submitted calls, not preempted resumes.
                pages.dirty = preempted = True
                preemptions += 1
                if victim is r:
                    break
            if index >= len(running):
                break
            if extra:
                pages.claim(extra)
            r.computed += take
            left -= take
            index += 1

        # Built-in q-depth persistently sorts *all* plain waiting positions in
        # the head window even when no admission is possible. Resumes stay first.
        width = max(0, WINDOW - len(paused))
        if policy == "q-depth" and pages.dirty and not preempted:
            waiting[:width] = sorted(
                waiting[:width], key=lambda x: -pages.idle.get(x.agent, 0)
            )
            pages.dirty = False

        first = True
        deferred = False
        while not preempted and left and len(running) < slots and (paused or waiting):
            pos = 0
            if first and not paused and len(waiting) > 1:
                opportunities += 1
                if policy not in ("q-depth", "fcfs"):
                    view = tuple(map(candidate, waiting[:WINDOW]))
                    pos = _choose(policy, view, state())
            first = False
            r = paused[0] if paused else waiting[pos]
            if defer is not None and not paused:
                defer_checks += 1
                if defer(candidate(r), state()):
                    defer_requests += 1
                    if running:
                        deferred = True
                        break
            need = r.prompt + r.generated
            if _aligned(need) > pages.free:
                if not paused and any(
                    _aligned(x.prompt) <= pages.free for x in waiting[:WINDOW]
                ):
                    fit_behind += 1
                break

            # Consume the hit before evicting for the new chunk; failures above
            # spend neither bypass credit nor KV pages.
            i = r.agent
            hit = pages.idle.pop(i, 0)
            pages.cached -= hit
            pages.dirty = True
            if paused:
                paused.pop(0)
                r.resume_wait += now - r.paused
                r.replays += r.computed - hit
            else:
                waiting.pop(pos)
                pages.pending.remove(i)
                order.append((i, r.call))
                r.admit, r.hit, r.admit_rank = now, hit, len(order)
                moved = False
                for earlier in waiting:
                    if earlier.rank < r.rank:
                        earlier.passes += 1
                        moved = True
                promoted += int(moved)
                streak = streak + 1 if moved else 0
            take = min(left, need - hit)
            r.computed = hit + take
            pages.claim(_aligned(r.computed))
            left -= take
            running.append(r)

        # One stopping cause per step with requests left. Preemption closes
        # admission for the entire remainder of that step.
        if paused or waiting:
            if preempted:
                kv_blocks += 1
            elif deferred:
                deferred_steps += 1
            elif len(running) >= slots:
                slot_blocks += 1
            elif not left:
                budget_blocks += 1
            else:
                kv_blocks += 1
        if left == budget:
            raise ValueError("No feasible progress")
        steps += 1
        running_sum += len(running)
        peak_running = max(peak_running, len(running))
        computed_tokens += budget - left
        now += latency + prefill * (budget - left)
        done = []
        for r in running:
            if r.computed != r.prompt + r.generated:
                continue
            r.generated += 1
            if r.generated == 1:
                r.first = now
            if r.generated != r.output:
                continue
            done.append(r)
            pages.release(r)
            i, t = r.agent, r.call
            histories[i] += ((r.prompt, r.output),)
            queue_s = (r.admit - r.at + r.resume_wait) / 1000
            lost = r.prior - r.hit
            ttft_s = (r.first - r.at) / 1000
            requests.append(
                {
                    "agent": i,
                    "call": t,
                    "prompt": r.prompt,
                    "output": r.output,
                    "enqueue_rank": r.rank,
                    "admit_rank": r.admit_rank,
                    "queue_s": queue_s,
                    "initial_queue_s": (r.admit - r.at) / 1000,
                    "resume_wait_s": r.resume_wait / 1000,
                    "ttft_s": ttft_s,
                    "duration_s": (now - r.at) / 1000,
                    "passed_by": r.passes,
                    "prior": r.prior,
                    "entry_hit": r.entry_hit,
                    "admit_hit": r.hit,
                    "lost": lost,
                    "queued_loss": r.entry_hit - r.hit,
                    "preemptions": r.preemptions,
                    "preempt_recompute": r.replays,
                }
            )
            task = tasks[i]
            task["passes"] += r.passes
            task["peak_passes"] = max(task["peak_passes"], r.passes)
            task["queue_s"] += queue_s
            task["lost"] += lost
            task["preemptions"] += r.preemptions
            task["preempt_recompute"] += r.replays
            if not t:
                task["first_wait_s"] = queue_s
                task["first_ttft_s"] = ttft_s
            if t + 1 == len(plan[i]):
                task["jct_s"] = (now - plan[i][0][0]) / 1000
                task["later_wait_s"] = task["queue_s"] - task["first_wait_s"]
            else:
                heappush(
                    events, (now + plan[i][t + 1][0], i, t + 1, r.prompt + r.output)
                )
        for r in done:
            running.remove(r)
    if pages.free != capacity or pages.pending or len(requests) != sum(map(len, plan)):
        raise ValueError("Incomplete replay")
    requests.sort(key=lambda row: row["admit_rank"])
    n = len(plan)
    warm = [r for r in requests if r["call"]]
    return {
        "mean_s": sum(r["jct_s"] for r in tasks) / n,
        "max_s": max(r["jct_s"] for r in tasks),
        "span_s": (now - origin) / 1000,
        "peak": max(r["passed_by"] for r in requests),
        "peak_session": max(r["passes"] for r in tasks),
        "preemptions": preemptions,
        "preempt_recompute": sum(r["preempt_recompute"] for r in requests),
        "promoted": promoted,
        "opportunities": opportunities,
        "slot_blocks": slot_blocks,
        "budget_blocks": budget_blocks,
        "kv_blocks": kv_blocks,
        "fit_behind": fit_behind,
        "defer_checks": defer_checks,
        "defer_requests": defer_requests,
        "deferred_steps": deferred_steps,
        "steps": steps,
        "peak_running": peak_running,
        "mean_running": running_sum / steps,
        "computed_tokens": computed_tokens,
        "evicted": pages.evicted,
        "queued_evicted": pages.queued_evicted,
        "cold_s": sum(r["first_ttft_s"] for r in tasks) / n,
        "return_s": sum(r["ttft_s"] for r in warm) / len(warm) if warm else 0,
        "lost": sum(r["lost"] for r in warm) / len(warm) if warm else 0,
        "order": order,
        "enqueue": enqueue,
        "tasks": tasks,
        "requests": requests,
    }
