"""Trader death versus early round resolution. Future ticks are labels only. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengeguard16 import OUT, compare, core, fit, run, wrapper
from worldbroad16 import development


def outcomes(tick, who, lead, down, lag):
    d = development()[0]
    t = core()
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    start = tick + lead * 64
    end = t["tick"] + t["remaining"] - start
    assert (end[who >= 0] >= 0).all()
    gun = np.zeros(len(tick), bool)
    for i in np.flatnonzero(down):
        lo, hi = np.searchsorted(log[:, 0], [ids[i], ids[i] + 1])
        _, stamp, a, b, weapon, kind, _ = log[lo:hi].T
        death = (b == who[i]) & (kind == 1) & (stamp == start[i] + 64 * lag[i])
        assert death.sum() == 1
        gun[i] = bool((death & (weapon == 1) & (a >= 0) & (a // 5 != who[i] // 5)).any())
    dt = lag * 64
    kill = gun & (dt > 0) & (dt <= end)
    return end, kill, kill & (dt < end)


def competing(x, y, terminal, k, obs, w, fold):
    # Each candidate has two alternatives relative to no terminal outcome in the window.
    a = np.zeros((len(k), 2, x.shape[1] * 2))
    a[:, 0, : x.shape[1]] = x
    a[:, 1, x.shape[1] :] = x
    pen = torch.full((a.shape[-1],), 30.0, dtype=torch.float64, device="cuda")
    pen[x.shape[1]] = 0.2  # Weak shrinkage for folds with rare competing events.
    sel = k[obs]
    label = np.c_[y[sel], terminal[sel]]
    assert (label.sum(1) <= 1).all()
    co = fit(
        a[obs].reshape(-1, a.shape[-1]),
        label.ravel() * 0.997 + 0.001,
        np.repeat(np.arange(len(obs)), 2),
        w[:, sel],
        True,
        pen=pen,
    )
    rate = np.exp((a * co[fold[k], None, :]).sum(2))
    prob = rate / (1 + rate.sum(1, keepdims=True))
    assert (prob.sum(1) <= 1).all()
    return prob[:, 0]


def audit(rows, split, meta, g, use, k, truth, who, lead, down, lag, tick, designs, w, fold, pool, p, event, *, calls):
    end, gun, strict = outcomes(tick, who, lead, down, lag)
    obs = np.flatnonzero(truth)
    eligible = use & event
    tests = [
        ("isolated", "base"),
        ("distance", "base"),
        ("near", "nearSwap"),
        ("group", "base"),
        ("isolated", "distance"),
        ("joint", "isolated"),
        ("jointBase", "base"),
        ("joint", "jointBase"),
    ]
    for label, y in [("any", down), ("gun", gun), ("before", strict)]:
        terminal = event & ~y & ((end <= 128) | down)
        cond = {}
        path = {}
        for name in ["base", "near", "nearSwap", "group", "distance", "isolated", "joint", "jointBase"]:
            x = designs[{"joint": "isolated", "jointBase": "base"}.get(name, name)]
            if name.startswith("joint"):
                r = competing(x, y, terminal, k, obs, w, fold)
            else:
                co = fit(x[obs], y[k[obs]], np.arange(len(obs)), w[:, k[obs]], True, pen=30)
                r = expit((x * co[fold[k]]).sum(1))
            pred = pool(truth * r)
            cond[name] = ((pred - y) ** 2)[:, None]
            danger = pool(p * r)
            path[name] = ((danger - y) ** 2)[:, None]
            for cutoff in [0, 0.05, 0.1]:
                sel = use & (danger >= cutoff)
                ok = sel & y
                calls.append(
                    dict(
                        split=split,
                        label=label,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        trades=eligible.sum(),
                        deaths=(eligible & down).sum(),
                        target=(eligible & y).sum(),
                        terminal=(eligible & terminal).sum(),
                        endAtTrade=(eligible & (end == 0)).sum(),
                        endWithin=(eligible & (end <= 128)).sum(),
                        atEnd=(eligible & down & (lag * 64 == end)).sum(),
                        afterEnd=(eligible & down & (lag * 64 > end)).sum(),
                        sameTick=(eligible & down & (lag == 0)).sum(),
                        expected_cond=pred[eligible].sum(),
                        calls=sel.sum(),
                        correct=ok.sum(),
                        false=(sel & ~ok).sum(),
                        expected=danger[sel].sum(),
                        half=(ok & (lead + lag >= 0.75)).sum(),
                        second=(ok & (lead + lag >= 1.25)).sum(),
                    )
                )
        for suffix, mask, values in [
            ("trades", eligible, cond),
            ("all", use, path),
            ("ongoing", eligible & (end > 0), cond),
        ]:
            compare(rows, meta, g, mask, 16, "terminal_" + suffix, split, values, tests, [label])
        print(calls[-1], flush=True)


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(wrapper, cache={}, rows=rows, calls=[], extension=partial(audit, calls=calls)), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeterminal16_{key}.csv", index=False, float_format="%.10f")
