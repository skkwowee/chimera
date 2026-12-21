"""What do separate player forecasts imply for a team race?

Combine Zephyr's held shot timing distributions. A helper can fire
in one of sixteen 125 ms bins or never qualify. Within each bin assume
independent uniform times conditional on selection. Integrate each
helper's probability of being first against all other helpers still
waiting. Two-point Gauss quadrature is exact for three other players.
The model cannot represent tick ties, which count as no unique first
shooter in the observations. Collapse to Arbor's four reporting bins.
Return damage has no time prediction, so use one uniform interval.
Trade events are mutually exclusive. Normalize only if their total
exceeds one. Compare the broad model with substitution of contact
specialists only where the same player has estimated sight.

The timing and response targets are distinct. The first shooter need
not be first to hit the attacker, nor the player who eventually trades.
All rows are held development examples.
"""

import numpy as np
from arborgrid16 import FILE
from history16 import OUT
from zephyrgrid16 import TASKS
from zephyrlens16 import path as expert
from zephyrnet16 import SPLITS
from zephyrnet16 import path as original


def path(s):
    return OUT / f"arborpool-{s}-local.npz"


def race(p):
    assert p.shape[1] == 4 and p.min() >= 0
    before = 1 - p.cumsum(2) + p
    end = 1 - p.sum(2)
    assert end.min() > -1e-6
    ans = np.zeros_like(p)
    for f in (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)):
        still = (before - f * p).clip(min=0)
        for j in range(4):
            a, b, c = [k for k in range(4) if k != j]
            ans[:, j] += 0.5 * p[:, j] * still[:, a] * still[:, b] * still[:, c]
    prob = end.clip(min=0).prod(1)
    np.testing.assert_allclose(ans.sum((1, 2)) + prob, 1, atol=1e-6)
    return ans, prob


def aggregate(g, ids, idx, tick, person):
    row = g["idx"][ids]
    valid = row >= 0
    source = np.searchsorted(idx, row)
    np.testing.assert_array_equal(idx[source[valid]], row[valid])
    shot = tick[source, :16] * valid[..., None]
    fired, none = race(shot)
    bins = np.add.reduceat(fired, [0, 1, 4, 8], axis=2)
    law = np.c_[bins.reshape(len(row), 16), none]

    def take(k):
        return person[source, TASKS.index(k)] * valid

    hit, no = race(take("counter")[:, :, None])
    trade = take("trade")
    rate = trade.sum(1, keepdims=True)
    trade /= rate.clip(min=1)
    death = 1 - (1 - take("death")).prod(1)
    win = take("win").sum(1) / valid.sum(1)
    return dict(
        shot=law,
        counter=np.c_[hit[:, :, 0], no],
        trade=np.c_[trade, 1 - trade.sum(1)],
        win=win,
        death=death,
        individual=shot.sum(2),
        cover=take("cover"),
        damage=take("counter"),
        loss=take("death"),
    )


def run(g, s):
    with np.load(original(s, "trace")) as f:
        idx = f["idx"]
        tick = f["tick"].astype(float)
        direct = f["direct"].astype(float)
    mask = np.isin(g["idx"], idx)
    use = mask.any(1)
    np.testing.assert_array_equal(mask[use], g["valid"][use])
    ids = np.flatnonzero(use)
    broad = aggregate(g, ids, idx, tick, direct)
    tick_exp = []
    direct_exp = []
    for key in ("aim", "share", "trace"):
        with np.load(expert(s, key)) as f:
            take = np.searchsorted(idx, f["idx"])
            np.testing.assert_array_equal(idx[take], f["idx"])
            np.testing.assert_array_equal(np.sort(g["idx"][mask & g["seen"]]), f["idx"])
            tick_exp.append(f["tick"].astype(float))
            direct_exp.append(f["direct"].astype(float))
    tick[take] = np.mean(tick_exp, 0)
    direct[take] = np.mean(direct_exp, 0)
    pool = aggregate(g, ids, idx, tick, direct)
    for method in (broad, pool):
        for key in ("shot", "counter", "trade"):
            p = method[key]
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p.min() > -1e-7
    np.savez(path(s), ids=ids, **pool, **{"base_" + k: v for k, v in broad.items()})
    print(s, len(ids), flush=True)


if __name__ == "__main__":
    with np.load(FILE) as f:
        g = dict(f)
    for s in SPLITS:
        run(g, s)
