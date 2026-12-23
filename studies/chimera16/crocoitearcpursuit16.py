"""Forecast newly arriving opponents versus those already lined up.
Only use poses through the +32 landmark. Compare relative closing
speed, ordinary motion, estimated sight and recent sound emissions.
No attenuation model or claim that a player perceived these cues.
"""

import numpy as np
import pandas as pd
from adamitenet16 import rotate
from crocoitearcview16 import g, k, m, prepare, read


def features(r, tick, i, j, models):
    z = read()

    def key(rr, tt, u, v):
        return (100 * rr.astype(np.int64) + 10 * u + v) * 10**7 + tt

    ids = key(z["r"], z["tick"], z["i"], z["j"])
    idx = np.argsort(ids)
    goal = key(r, tick, i, j)
    q = idx[np.searchsorted(ids[idx], goal)]
    np.testing.assert_array_equal(ids[q], goal)
    now = z["x"][q, np.flatnonzero(z["off"] == 32)[0]]
    old = z["x"][q, np.flatnonzero(z["off"] == 16)[0]]
    row = np.arange(len(q))
    live = now[:, :, 5] > 0
    slot = np.arange(10)
    mask = live & (slot // 5 != j[:, None] // 5) & (slot != i[:, None])
    assert live[row, j].all()
    at = (100 * r[:, None].astype(np.int64) + slot) * 10**7 + tick[:, None] + 32
    clock = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, u, _, _, kind, _ = f["events"].T
        ok = (u >= 0) & (kind == 3)
        clock["step"] = np.sort((100 * rr[ok].astype(np.int64) + u[ok]) * 10**7 + t[ok])

    def recent(name, delay):
        events = clock[name]
        n = np.searchsorted(events, at - delay, "right") - 1
        return np.exp(-np.where(n >= 0, at - delay - events[n.clip(0)], 999).clip(0, 999) / 16)

    def relation(x):
        pos = x[:, :, :3]
        delta = pos[row, j, None] - pos
        dist = np.linalg.norm(delta, axis=2).clip(1)
        return np.exp(-dist / 750), delta / dist[:, :, None]

    prox, unit = relation(now)
    speed = (now[:, :, :3] - old[:, :, :3]) / 16
    speed[np.linalg.norm(speed, axis=2) > 5] = 0
    toward = (speed * unit).sum(2) / 4
    other = -(speed[row, j, None] * unit).sum(2) / 4
    aim = (k.position(now[:, None], 0)[1] * unit).sum(2)
    tight = np.exp((aim.clip(-1, 1) - 1) * 12)

    def pool(*fields):
        return np.column_stack([f for v in fields for f in ((v * mask).max(1), (v * mask).sum(1))])

    geo = np.c_[models["other"], pool(prox, tight * prox)]
    motion = np.c_[geo, pool(np.linalg.norm(speed, axis=2) * prox / 4)]
    closing = np.c_[motion, pool(toward * prox, other * prox)]
    out = dict(
        base=models["other"],
        geo=geo,
        motion=motion,
        closing=closing,
        reverse=np.c_[motion, pool(-toward * prox, -other * prox)],
    )
    peer = rotate(live)
    for name, delay in [("reports", 0), ("stale", 32), ("wrong", 0), ("fire", 0), ("steps", 0)]:
        shot = recent("shot", delay)
        step = recent("step", delay)
        if name == "wrong":
            shot = np.take_along_axis(shot, peer, axis=1)
            step = np.take_along_axis(step, peer, axis=1)
        if name == "fire":
            step *= 0
        if name == "steps":
            shot *= 0
        out[name] = np.c_[closing, pool(prox * shot, prox * step), shot[row, j], step[row, j]]
    return out


def main():
    d, r, tick, models, y, link, other, _, _, i, j, lag, fresh, _, _, _ = prepare()
    x = features(r, tick, i, j, models)
    obs = np.c_[y[:, 1], lag <= 16, (lag > 16) & (lag <= 128), y[:, 2:]]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        err = {}
        for name, v in x.items():
            p = np.zeros_like(obs)
            for tr, te in zip(*cv, strict=True):
                base, st = m.transform(v, tr)
                coef = np.stack([m.logistic(base, t, penalty=60) for t in obs[tr].T], 1)
                p[te] = m.expit(st(v[te]) @ coef)
            err[name] = (p - obs) ** 2
        for scope, mask in dict(all=r >= 0, closed=fresh & ~link, clear=fresh & ~link & ~other).items():
            ids, inv = np.unique(r[mask], return_inverse=True)
            loss = {}
            for name, v in err.items():
                out = np.zeros((len(ids), 5))
                np.add.at(out, inv, v[mask])
                loss[name] = out / np.bincount(inv)[:, None]
            for a, b in [
                ("base", "geo"),
                ("base", "closing"),
                ("motion", "closing"),
                ("reverse", "closing"),
                ("base", "reports"),
                ("closing", "reports"),
                ("wrong", "reports"),
                ("stale", "reports"),
                ("fire", "reports"),
                ("steps", "reports"),
            ]:
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    scope,
                    a + "_vs_" + b,
                    ["alternate", "early", "late", "death", "win"],
                    loss[a],
                    loss[b],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitearcpursuit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
