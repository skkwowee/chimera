"""Iolite. Allow a full reply window after every opposing gun kill.

Read 32 ticks after the gun death at the center of a Benitoite pause.
Keep the same quiet teammate eligibility and every active participant.
For each victim the five potential opposing gun killers plus null are
mutually exclusive. Three death windows are 1..31, 32..63 and 64..192.
A reply must occur within 96 ticks strictly after that kill (possibly
after tick 192). A different ally shoots the killer dead and survives
at least the return tick. Survival here means the killer lives for the
next 96 ticks or until round end. Late first requires no earlier
casualty of any type. Simultaneous first victims count separately.
All fields after the read are labels or evaluation diagnostics only.
"""

import numpy as np
from benitoiteall16 import OUT, result, saved

RESULT = OUT / "iolitebank-labels-local.npz"
TASK = ("kill", "secure", "trade", "untraded", "late", "late_safe", "first_safe")


def build(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    n = len(z["r"])
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    dead = np.full((n, 10), 999, np.int16)
    killer = np.full((n, 10), 10, np.int8)
    action = np.full(n, 999, np.int16)
    for a, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, t, s, v, gun, kind, hp = raw[l:h].T
        lag = t - z["tick"][a]
        valid = (lag > 0) & (lag <= 288)
        loss = valid & (kind == 1) & (v >= 0)
        dead[a, v[loss]] = lag[loss]
        k = loss & (gun == 1) & (s >= 0) & (s // 5 != v // 5)
        killer[a, v[k]] = s[k]
        shot = valid & (gun == 1) & (kind == 2) & (s >= 0)
        hit = valid & (gun == 1) & (kind == 0) & (hp > 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        action[a] = lag[shot | hit].min(initial=999)
    np.testing.assert_array_equal(np.where(dead <= 192, dead, 999), z["dead"])
    np.testing.assert_array_equal(np.where(dead <= 192, killer, 10), z["killer"])
    row = np.arange(n)[:, None, None]
    slot = z["order"].reshape(-1, 2, 5)
    tick = dead[row, slot]
    shooter = killer[row, slot].clip(max=9)
    fall = dead[row, shooter]
    helper = killer[row, shooter]
    kill = result(z)[..., 0] > 0
    trade = (
        (helper < 10) & (helper != slot) & (fall > tick) & (fall <= tick + 96) & (dead[row, helper.clip(max=9)] > fall)
    )
    survived = fall > tick + 96
    branch = np.searchsorted([31, 63, 192], tick)
    late = branch == 2
    first = tick == dead.min(1)[:, None, None]
    y = np.stack([np.ones_like(trade), survived, trade, ~trade, late, late & ~trade, late & ~trade & first], -1)
    y = kill[..., None] & y[..., None, :]
    assert not (y[..., 1] & y[..., 2]).any()
    assert (y[..., 2] >= result(z)[..., 2]).all()
    print(TASK, y.sum((0, 1, 2, 3)), flush=True)
    print("window", np.bincount(branch[kill.any(-1)]), flush=True)
    return dict(
        r=z["r"],
        tick=z["tick"],
        truth=y,
        branch=branch.astype("i1"),
        first_loss=first,
        dead_ext=dead,
        killer_ext=killer,
        activity_lag=action,
    )


if __name__ == "__main__":
    np.savez(RESULT, **build(saved()))
