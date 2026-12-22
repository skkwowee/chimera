"""Iris. Outcome and lead-time audit of the first simultaneous sight.
Retrospective groups by trade, repeat, and both surviving. Compare
with the earlier strict Access probability for the helpers' team at
the original kill. Update time and intervening events vary. Observed
residuals in these selected groups have no causal interpretation.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development
from iriscue16 import OUT, data, sight_frames, unit


def main():
    z, t = data()
    left, _ = sight_frames(z, t)
    valid = (left[:, :, :, 3] > 0) & t["mates"][:, None]
    live = (valid.sum(2) >= 2) & (z["remaining"][t["h"], None] > np.arange(9) * 8)
    obs = np.flatnonzero(live.any(1))
    age = live[obs].argmax(1)
    r = z["r"][t["h"][obs]]
    origin = z["tick"][t["h"][obs]]
    order = np.lexsort((origin, t["hero"][obs], origin + age * 8, r))
    _, keep = np.unique(np.c_[r, origin + age * 8, t["hero"][obs]][order], axis=0, return_index=True)
    ix = obs[order[keep]]
    age = age[order[keep]]
    h = t["h"][ix]
    e = t["hero"][ix]
    tick = z["tick"][h] + age * 8
    lead = 128 - age * 8
    visible = valid[ix, age]
    candidates = np.sort(np.argsort(np.where(visible, -left[ix, age, :, 6], 2), axis=1, kind="stable")[:, :2], axis=1)
    row = np.arange(len(ix))[:, None]
    x = z["grid"][h, 3 + age]
    delta = x[row, candidates, :3] - x[np.arange(len(ix)), e, None, :3]

    ray = unit(delta)
    angle = np.degrees(np.arccos((ray[:, 0] * ray[:, 1]).sum(1).clip(-1, 1)))

    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    fire = np.zeros((len(ix), 2))
    damage = np.zeros_like(fire)
    times = np.full((len(ix), 2), 999)
    finish = np.full_like(times, 999)
    repeat = np.full_like(times, 999)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"][h], z["r"][h] + 1])
    for n, (l, u) in enumerate(zip(lo, hi, strict=True)):
        _, at, i, j, gun, kind, hp = ev[l:u].T
        dt = at - tick[n]
        past = (dt > -32) & (dt <= 0) & (gun == 1)
        future = (dt > 0) & (dt <= lead[n]) & (gun == 1)
        for q, a in enumerate(candidates[n]):
            fire[n, q] = (past & (kind == 2) & (i == a)).sum()
            hit = (kind == 0) & (i == a) & (j == e[n]) & (hp > 0)
            damage[n, q] = (past & hit).sum()
            times[n, q] = dt[future & hit].min(initial=999)
            finish[n, q] = dt[future & (kind == 1) & (i == a) & (j == e[n])].min(initial=999)
            repeat[n, q] = dt[future & (kind == 1) & (i == e[n]) & (j == a)].min(initial=999)
    both = times.max(1) < 999
    trade = finish.min(1) < 999
    late = trade & (times.argmin(1) != finish.argmin(1)) & (times[:, 0] != times[:, 1])
    assert np.all(times[finish < 999] <= finish[finish < 999])
    d = development()[0]
    r = z["r"][h]
    y = d.win.to_numpy(float)[r]
    with np.load(OUT / "dahliavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        prior = f["access"][h]
    win = np.where(e < 5, 1 - y, y)
    base = np.where(e < 5, 1 - prior, prior)
    assert np.isfinite(base).all()
    safe = (t["death"][ix[:, None], candidates] > 128).all(1)
    lost = repeat.min(1) < 999
    go = angle >= 30
    assert (trade.sum(), (trade & go).sum(), go.sum(), len(h)) == (134, 41, 50, 221)
    rows = []
    for key, q in dict(
        all=h >= 0,
        wide=go,
        narrow=~go,
        trade=trade,
        miss=~trade,
        repeat=lost,
        survive=trade & safe,
        sacrifice=trade & ~safe,
        both=both,
        finish=late,
        wide_trade=go & trade,
        narrow_trade=~go & trade,
    ).items():
        times = finish.min(1)[q & trade] / 64
        rows.append(
            dict(
                group=key,
                n=q.sum(),
                rounds=len(np.unique(r[q])),
                trades=trade[q].sum(),
                safe=safe[q].sum(),
                repeats=lost[q].sum(),
                wins=win[q].sum(),
                rate=win[q].mean(),
                prior=base[q].mean(),
                **bootstrap(d, r[q])(win[q] - base[q]),
                median=np.median(times) if len(times) else None,
                long=(times >= 1).sum(),
            )
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "irisangle.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
