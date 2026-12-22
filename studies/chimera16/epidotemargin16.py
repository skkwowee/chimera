"""Epidote. Does the side getting the next kill keep the player advantage?

Follow the first unique opposing gun death by five seconds. Count
*all* deaths after pause through two seconds from that kill or earlier
round end. Replace the killer-fate suffix by net relative headcount
gain for the killing side, cancellation, or reversal. Do not assume a
surviving killer implies the side gained. Include all nulls unchanged.
Use Dolomite's initialization and network, integrating the same three
buy hypotheses as Epidote. Parallel shares conversion over time. Strict
joint Brier against Direct. Secondary study after inspecting the modest
win gains from incorporating just the first killer's own fate.
"""

import numpy as np
from dolomitevalue16 import logistic, scale, target
from epidotenet16 import OUT, run
from epidotenet16 import load as source
from scipy.special import expit

MAIN = ("parallel", "direct", "ledger", "motion", "chain")
TEST = ("wrong", "team", "backward", "prior", "solo")


def path(s, k):
    return OUT / f"epidotemargin-{s}-{k}-local.npz"


def load(second=False):
    assert not second
    z = source()
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    a, b = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    y = z["code"].copy()
    for k in np.flatnonzero(y != 90):
        part = ev[a[k] : b[k]]
        d = part[:, 1] - z["tick"][k]
        hit = (d > 0) & (d <= z["delay"][k] + 128)
        victim_side = part[hit, 3] // 5
        killer_side = z["side"][k] ^ ((y[k] // 3) % 2)
        diff = (victim_side != killer_side).sum() - (victim_side == killer_side).sum()
        y[k] = y[k] // 3 * 3 + 1 - int(np.sign(diff))
    print("conversions", np.bincount(y[y < 90] % 6), flush=True)
    z["original"] = z["code"]
    z["code"] = y
    return z


def prices(z, s):
    x = z["ledger"]
    q = target(z)
    y = z["win"].astype("f")
    v = np.eye(19, dtype="f")[np.where(z["code"] == 90, 18, z["code"] % 18)]
    value = np.zeros_like(z["next_" + s])
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        a = scale(x, tr)(x)
        b = logistic(np.c_[a[tr], 4 * q[tr], 4 * v[tr]], y[tr])
        value[te] = expit((a[te] @ b[:-22])[:, None, None] + 4 * b[-22:-19, None] + 4 * b[-19:])
    return value


if __name__ == "__main__":
    run(False, MAIN, TEST, dest=path, source=load)
