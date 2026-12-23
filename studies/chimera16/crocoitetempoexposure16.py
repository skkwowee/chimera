"""Development-only retrospective exposure audit after a nonfatal hit.

Among actual trades in the pulse cohort, select the earliest eligible
report per round (stable source order on ties). Use the eventual trader's
identity, hence never a prospective alert. Both duelists survive to +16.
All features end by +16. A trader's death must be strictly after the
trade by +128, a shorter risk window when the trade is late. Exposures
are estimated rays, not evidence an opponent noticed the trader.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import degrees, rays
from crocoiteonsetnet16 import k as logs
from crocoitepulserays16 import refresh
from crocoitepulsescore16 import at, m, slot, timing
from crocoiterelaychain16 import development, eligible, g, sample, targets


def prepare(z, d):
    y = targets(z)[:, 2:]
    trade = y.sum(1) > 0
    idx = np.flatnonzero(eligible(z))[trade]
    actor = y[trade].argmax(1)
    order = np.lexsort((idx, z["t"][idx], z["r"][idx]))
    first = order[np.unique(z["r"][idx][order], return_index=True)[1]]
    idx, u = idx[first], actor[first]
    s, v = (h[idx] for h in timing(z))
    r = z["r"][idx]
    i, j = z["i"][idx], z["j"][idx]
    t = z["t"][idx]
    q = np.arange(len(r))
    clock = logs.events()["dead"]
    key = (r.astype(np.int64) * 100 + u) * 10**7 + t
    death = np.append(clock, 10**17)[np.searchsorted(clock, key + 17)] - key
    assert (death > s).all() and (s > v).all() and (s <= 128).all()
    meta = d.iloc[r].reset_index(drop=True)
    won = meta.win.to_numpy() == (u < 5)
    obs = np.c_[death <= 128, won].astype(float)
    slot_id = np.arange(10)
    pose = at(z, 16)[idx]
    live = pose[:, :, 5] > 0
    allies = (slot_id // 5 == u[:, None] // 5) & live
    foes = (slot_id // 5 != u[:, None] // 5) & live & (slot_id != i[:, None])
    free = allies & (slot_id != u[:, None]) & (slot_id != j[:, None])
    assert live[q, u].all()
    # Next living teammate, excluding the victim and the actual trader.
    shift = (slot_id - u[:, None]) % 5
    peer = np.where(free.any(1), np.where(free, shift, 6).argmin(1), u)
    views = refresh(z)[idx]

    def geometry(a, visibility, p):
        dist = np.linalg.norm(a[:, :, :3] - a[q, p, None, :3], axis=2)
        clear = visibility[q, :, p] & foes
        aim = degrees(a)[q, :, p]
        focused = np.exp(-aim / 10) * clear * (a[:, :, 14] <= 0)
        return np.c_[clear.any(1), focused.max(1), (np.exp(-dist / 850) * foes).max(1)]

    current = geometry(pose, views[:, 1, :, :, 0], u)
    prior = geometry(at(z, -1)[idx], rays(z)[idx, 2, :, :, 0], u)
    middle = geometry(at(z, 8)[idx], views[:, 0, :, :, 0], u)
    wrong = geometry(pose, views[:, 1, :, :, 0], peer)
    dist = np.linalg.norm(pose[q, u, :3] - pose[q, i, :3], axis=1)
    hp = pose[:, :, 5]
    base = np.c_[
        u < 5,
        allies.sum(1),
        foes.sum(1),
        (hp * allies).sum(1),
        (hp * foes).sum(1),
        hp[q, u],
        pose[q, u, 7],
        pose[q, u, 14] > 0,
        dist,
    ]
    designs = dict(
        base=base,
        full=np.c_[base, current],
        old=np.c_[base, prior],
        mid=np.c_[base, middle],
        wrong=np.c_[base, wrong],
        distance=np.c_[base, current[:, 2]],
    )
    for out in (0, 1):
        ids = np.flatnonzero((current[:, 0] > 0) & (obs[:, 0] == out))
        if len(ids):
            a = ids[0]
            print(
                meta.demo.iloc[a],
                meta["round"].iloc[a],
                t[a],
                slot(i[a]),
                slot(j[a]),
                slot(u[a]),
                v[a],
                s[a],
                death[a] if death[a] <= 128 else "survived",
                won[a],
            )
    return r, meta, designs, obs, current[:, 0] > 0, peer != u, s


def main():
    d, z = development()[0], sample()
    r, meta, x, y, clear, choice, s = prepare(z, d)
    rows = []
    keys = ["death", "side_win"]
    for name, mask in dict(first=s > 0, choice=choice, early=s <= 64).items():
        frame = meta[mask].reset_index(drop=True)
        yes = clear[mask]
        code = pd.factorize(frame.series)[0]
        n = code.max() + 1
        draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)

        def mean(a, response, draws=draws, code=code):
            den = draws @ np.bincount(code, weights=a)
            num = draws @ np.bincount(code, weights=a * response)
            return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)

        for key, response in zip(keys, y[mask].T, strict=True):
            diff = mean(yes, response) - mean(~yes, response)
            lo, hi = np.nanquantile(diff, [0.025, 0.975])
            rows.append(
                dict(
                    panel="observed",
                    scope=name,
                    endpoint=key,
                    n=len(frame),
                    exposed=yes.sum(),
                    events=response[yes].sum(),
                    other_events=response[~yes].sum(),
                    one=response[yes].mean(),
                    two=response[~yes].mean(),
                    difference=response[yes].mean() - response[~yes].mean(),
                    series_low=lo,
                    series_high=hi,
                    series_n=n,
                    exposed_series=len(np.unique(code[yes])),
                    trade_tick_exposed=s[mask][yes].mean(),
                    trade_tick_other=s[mask][~yes].mean(),
                )
            )
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        err = {}
        for name, v in x.items():
            p = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                a, st = m.transform(v, tr)
                p[te] = m.expit(st(v[te]) @ np.column_stack([m.logistic(a, target[tr], penalty=30) for target in y.T]))
            err[name] = (p - y) ** 2
        for scope, mask in dict(first=s > 0, choice=choice).items():
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        meta[mask].reset_index(drop=True),
                        "brier",
                        split,
                        scope,
                        k + "_vs_full",
                        keys,
                        v[mask],
                        err["full"][mask],
                    )
        print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempoexposure.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
