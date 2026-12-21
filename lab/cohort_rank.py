"""Online rank functions. All costs are in approximate service milliseconds."""

from functools import lru_cache

from duration_model import predict

STEP = 18.0
PREFILL = 0.14
GAP = 850.0
RANKS = (
    "one",
    "program",
    "warm",
    "return",
    "prefill",
    "length",
    "session",
    "hot-prefill",
    "hot-length",
    "hot-session",
    "hot-last",
    "hot-area",
    "hot-follow",
)


@lru_cache(maxsize=2048)
def forecast(prompt, history):
    return predict(prompt, history)


def cost(name, c):
    """Scalar key, smaller values get earlier service. No future fields."""
    miss = c.prompt - c.hits
    if name == "one":
        return -c.hits
    if name == "program":
        return c.first_ms
    if name == "warm":
        return -int(c.hits > 0)
    if name == "return":
        return -int(bool(c.history))
    if name == "prefill":
        return miss
    if name == "last":
        return -c.history[-1][1] if c.history else 0
    now, later, extra, follow = forecast(c.prompt, c.history)
    if name == "area":
        return now * (c.prompt + (now + 1) / 2)
    if name == "follow":
        return follow
    elapsed = PREFILL * miss + STEP * now
    if name == "length":
        return elapsed
    if name == "session":
        # Only the next gap is estimated; later volumes are unconditional.
        return elapsed + STEP * later + PREFILL * extra + GAP * follow
    raise ValueError(name)


def ranker(name):
    if name not in RANKS:
        raise ValueError(name)
    hot = name.startswith("hot-")
    mode = name.removeprefix("hot-")

    def choose(view, state):
        if hot:
            warm = [i for i, c in enumerate(view) if c.hits]
            if not warm:
                return 0
            if len(warm) == 1:
                return warm[0]
            options = warm
        else:
            options = range(len(view))
        return min(options, key=lambda i: cost(mode, view[i]))

    return choose
