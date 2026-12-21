"""P19: online structural forecasts for serial, append-only Agent calls.

Standard library only. Coefficients are fitted offline on P17's dev partition.
The predictor never receives request identity, current output or future calls.
"""

from math import log2
from operator import mul

History = tuple[tuple[int, int], ...]
Forecast = tuple[float, float, float, float]
Model = tuple[str, tuple[tuple[float, ...], ...]]


def features(kind: str, prompt: int, history: History) -> tuple[float, ...]:
    if prompt <= 0:
        raise ValueError("Expected positive prompt length")
    if kind == "mean":
        return (1.0,)
    base = (1.0, prompt / 8192)
    if not history:
        return base + (max(0, prompt - 16384) / 8192,) if kind == "hinge" else base

    q, last = history[-1]
    added = prompt - q - last
    if added <= 0:
        raise ValueError("Expected a private append-only chain")
    base += (log2(1 + added / 64),)
    if kind == "size":
        return base
    total = sum(y for _, y in history)
    base += (total / 256, last / 256, len(history))
    if kind == "hinge":
        base += (
            max(0, total - 256) / 256,
            max(0, last - 256) / 256,
            max(0, log2(added / 512)),
        )
    return base


def estimate(model: Model, prompt: int, history: History) -> Forecast:
    kind, weights = model
    x = features(kind, prompt, history)
    current, future, additions, follow = (sum(map(mul, w, x)) for w in weights)
    probability = min(1.0, max(0.0, follow))
    # Follow-up volumes were fitted conditionally on a continuation.
    return (
        max(1.0, current),
        probability * max(1.0, future),
        probability * max(1.0, additions),
        probability,
    )


# Regenerate with duration_study.py fit; no model or data files on the hot path.
COLD: Model = (
    "hinge",
    (
        (132.6918186377, 36.8696276189, 20.5247248861),
        (395.7270121735, 8.2483584796, -110.3124457104),
        (3034.9962427975, -505.8454898119, -286.2867576523),
        (1.0, 0.0, 0.0),
    ),
)
RETURN: Model = (
    "path",
    (
        (
            151.3954365447,
            3.003146009,
            31.3069474908,
            -11.1240571092,
            -11.7409791164,
            -13.682630439,
        ),
        (
            460.7624279781,
            -35.4853184406,
            -4.2779951606,
            -62.0358692983,
            -57.0702754824,
            2.1445119132,
        ),
        (
            2245.712064912,
            -359.2719701921,
            20.4133220723,
            -984.5115089561,
            -41.5844480539,
            382.3000362141,
        ),
        (
            0.7267608445,
            -0.0494128875,
            -0.0053200447,
            -0.2256652017,
            0.017107631,
            0.0549898803,
        ),
    ),
)


def predict(prompt: int, history: History) -> Forecast:
    """Predict current output, later outputs, later added inputs, P(later call).

    History contains completed (full prompt length, actual output length) pairs.
    The two future volumes are unconditional expectations excluding this call.
    """
    return estimate(RETURN if history else COLD, prompt, history)
