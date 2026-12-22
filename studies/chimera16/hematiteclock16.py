"""Hematite. Predict who is about to join a fight versus already in it.

At +16, partition the first return by the responder's shot history.
Old includes active fire and any missing upcoming discharge. Fresh
requires no discharge through the past half second and a first shot
32..63 ticks or 64+ ticks after pause and no later than first damage.
Outcomes within two seconds or round end, as in Garnet. Compare a
model trained on all responses to training for fresh responses alone.
"""

import numpy as np
from garnetnet16 import run
from hematitenet16 import OUT, features, load

MAIN = ("cover", "baseline", "time", "deaf", "plain", "direct")
TEST = (
    "misplaced",
    "wrong",
    "team",
    "older",
    "silent",
    "audio",
    "step",
    "gun",
    "no_history",
    "prior",
    "swap",
    "static",
)
SINGLE = ("target",)


def path(s, k):
    return OUT / f"hematiteclock-{s}-{k}-local.npz"


def encode(z, single=False):
    y = z["code"]
    onset = np.where(z["fresh"], 1 + (z["shot"] >= 64).astype(int), 0)
    target = np.where(y < 90, 18 * (y // 18) + 6 * onset + y % 6, 90)
    np.testing.assert_array_equal(target % 18 >= 6, z["fresh"])
    assert not z["flags"][np.flatnonzero(z["fresh"]), y[z["fresh"]] // 18, 1].any()
    if single:
        target = np.where(z["fresh"], target, 90)
    return target


def main():
    z = load()
    code = encode(z)
    rare = encode(z, True)
    run(MAIN, TEST, lambda: dict(z, code=code), features, path)
    run(SINGLE, (), lambda: dict(z, code=rare), features, path)


if __name__ == "__main__":
    main()
