"""Held-team/map helper forecasts in non-overlapping half-second intervals.
Use only scored development demos for training and testing. Start the clock
at the first eligible injury, then skip 32 ticks globally within that round.
"""

import numpy as np
import pandas as pd
from allrank16 import Angles, clear, inputs
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit


def extract(d, archive="allhit"):
    z = dict(np.load(OUT / f"{archive}-local.npz"))
    row, j, i, tick = (z[a] for a in ("r", "j", "i", "tick"))
    pose = z["pose"]
    slots = np.arange(10)
    pool = (pose[:, 0, :, 5] > 0) & (slots != j[:, None]) & (slots // 5 == j[:, None] // 5)
    need = pool | (slots == j[:, None]) | (slots == i[:, None])
    ok = ((pose[:, :, :, 5] > 0) | ~need[:, None, :]).all((1, 2))
    take = ok & (pool.sum(1) >= 2) & (~pool | z["fresh"]).all(1)
    u, k = np.where(take[:, None] & pool)
    ev, start, rev = np.unique(u, return_index=True, return_inverse=True)
    assert (row[ev] < len(load_forecasts()[0])).sum() == 9391
    a = z["reply"][u, k]
    b = z["incoming"][u, k]
    lag = np.minimum.reduceat(a, start)
    first = lag < np.minimum.reduceat(b, start)
    label = (a == lag[rev]) & first[rev]
    keep = np.zeros(len(ev), bool)
    prev = {}
    for m in np.lexsort((j[ev], tick[ev], row[ev])):
        e = ev[m]
        if tick[e] > prev.get(row[e], -100) + 32:
            keep[m] = True
            prev[row[e]] = tick[e]
    keys = list(zip(row[u[label & keep[rev]]], (tick[u] + a)[label & keep[rev]], k[label & keep[rev]]))
    assert len(set(keys)) == len(keys)

    def features(t):
        return inputs(pose[u, t, k], pose[u, t, i[u]], pose[u, t, j[u]])

    f = [features(0), features(1)]
    rays = np.zeros((len(k), 2), bool)
    for name, ix in d.iloc[row[u]].groupby("map").indices.items():
        mesh = Angles(name, None)
        for t, (eye, body, _) in enumerate(f):
            rays[ix, t] = clear(mesh.scene, eye[ix], body[ix])
    now, old = f[0][2], f[1][2]

    def add(x, t):
        return np.c_[x, rays[:, t], rays[:, t] * x[:, 2]]

    recent = add(now, 0)
    past = add(old, 1)
    models = dict(distance=now[:, 1:2], pose=now, ray=recent, prior=past, sequence=np.c_[recent, past])
    return row[ev], ev, k, start, rev, lag, keep, label, models


def main():
    d = development()[0]
    r, ev, k, start, rev, lag, keep, y, models = extract(d)
    assert r.max() < len(load_forecasts()[0])
    print(len(ev), keep.sum(), y.sum(), y[keep[rev]].sum())
    rows = []
    for split in ("teams", "maps"):
        pred = {name: np.full(len(k), np.nan) for name in [*models, "spaced"]}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(r, tr)[rev], np.isin(r, te)[rev]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[rev[a]]]) & set(d.series.iloc[r[rev[b]]])
            for name, x in models.items():
                assert np.isnan(pred[name][b]).all()
                pred[name][b] = fit(x, y, a, b)
            pred["spaced"][b] = fit(models["ray"], y, a & keep[rev], b)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"allspace-{split}-local.npz", ev=ev, k=k, rev=rev, start=start, keep=keep, **pred)
        nearest = np.lexsort((k, -models["distance"].ravel(), rev))[start]
        for key, p in pred.items():
            top = np.lexsort((k, -p, rev))[start]
            for scope, m in dict(all=np.ones(len(ev), bool), spaced=keep).items():
                gain = ((pred["distance"] - y) ** 2 - (p - y) ** 2)[m[rev]]
                by = pd.Series(gain).groupby(d.series.to_numpy()[r[rev[m[rev]]]]).agg(["sum", "size"])
                draw = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                lo, hi = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
                for level in (0, 0.1, 0.2):
                    a = np.flatnonzero(m & (p[top] >= level))
                    if not len(a):
                        continue
                    good = a[y[top[a]]]
                    rows.append(
                        dict(
                            split=split,
                            model=key,
                            scope=scope,
                            level=level,
                            eligible=m.sum(),
                            calls=len(a),
                            events=(lag[a] < 33).sum(),
                            ally_first=np.maximum.reduceat(y, start)[a].sum(),
                            hits=len(good),
                            nearest=y[nearest[a]].sum(),
                            false_calls=len(a) - len(good),
                            rate=len(good) / len(a),
                            forecast=p[top[a]].mean(),
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                            brier=np.mean((p[m[rev]] - y[m[rev]]) ** 2),
                            gain=gain.mean(),
                            lower=lo,
                            upper=hi,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allspace.csv", index=False)
    print(out.query("scope=='spaced' and level!=.1").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
