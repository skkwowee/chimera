"""Threat identity controls of two-second teammate death risk after nonlethal hits."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrescue16 import OUT, compare, fit, folds, main, store


def audit(b, d, src, n, a, i, j, live, motion, pooled):
    r = a["r"][i]
    tick = a["tick"][i]
    delay = a["lost"][i, j]
    y = delay <= 128
    earliest = np.full(r.max() + 1, 10**9)
    np.minimum.at(earliest, r, tick)
    first = tick == earliest[r]
    x = np.c_[motion, pooled]
    h = np.arange(len(i))
    valid = live & (np.arange(10) // 5 != j[:, None] // 5)
    pos = a["pose"][i, -1, :, 2:5]
    near = np.exp(-np.linalg.norm(pos - pos[h, j, None], axis=2) / 800) * valid
    with np.load(store("ray")) as ray:
        rays = np.stack([ray["wall" + lag][i] & ~ray["smoke" + lag][i] for lag in ("32", "16", "8", "0")], 1)
    incoming = rays[h, :, :, j] & valid[:, None]
    outgoing = rays[h, :, j, :] & valid[:, None]
    np.testing.assert_array_equal(outgoing[:, -1].any(1), pooled[:, 1])

    def features(lines):
        values = lines[:, -1] * near
        slot = values.argmax(1)
        visible = values.max(1) > 0
        alt = slot.copy()
        for delta in range(4, 0, -1):
            other = (slot + delta) % 5 + slot // 5 * 5
            alt = np.where(valid[h, other], other, alt)
        return values.max(1), lines[h, :3, slot] & visible[:, None], lines[h, :3, alt] & visible[:, None]

    pi, history, wrong = features(incoming)
    po, back, _ = features(outgoing)
    assert sum(pi > 0) == 345
    current = np.c_[x, po, pi, pi > 0]
    models = dict(
        near=np.c_[x, po],
        current=current,
        history=np.c_[current, history],
        opposite=np.c_[current, back],
        wrong=np.c_[current, wrong],
        duration=np.c_[current, history.sum(1)],
        anyone=np.c_[current, incoming[:, :3].any(2)],
    )
    index = dict(zip(n["r"], src, strict=True))
    rows = []
    alerts = []
    for k, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, np.arange(len(i))].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        pred = {tag: fit(design, y, w, te) for tag, design in models.items()}
        exposed = pi > 0
        for tag in ("current", "history", "wrong"):
            route = pred["near"].copy()
            weights = tr[:, exposed].astype("f") / np.bincount(r[exposed])[r[exposed]].astype("f")
            route[exposed] = fit(models[tag][exposed], y[exposed], weights, te[exposed])
            pred["route" + tag] = route
        vals = {tag: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for tag, v in pred.items()}
        for scope, take in dict(all=i >= 0, first=first, exposed=pi > 0, multi=(pi > 0) & (valid.sum(1) > 1)).items():
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                k[:-1],
                vals,
                [
                    ("routehistory", "near"),
                    ("routehistory", "routecurrent"),
                    ("routehistory", "routewrong"),
                    ("routehistory", "history"),
                    ("current", "near"),
                    ("history", "near"),
                    ("history", "current"),
                    ("history", "opposite"),
                    ("history", "wrong"),
                    ("history", "duration"),
                    ("history", "anyone"),
                ],
                ["brier", "log"],
            )
            for tag, v in pred.items():
                for cut in (0, 0.1, 0.2, 0.3, 0.5):
                    flag = take & (v >= cut)
                    hit = flag & y
                    if not flag.any():
                        continue
                    alerts.append(
                        dict(
                            split=k[:-1],
                            scope=scope,
                            model=tag,
                            cut=cut,
                            eligible=take.sum(),
                            deaths=y[take].sum(),
                            alerts=flag.sum(),
                            hits=hit.sum(),
                            mean=v[flag].mean(),
                            observed=y[flag].mean(),
                            median_ticks=np.median(delay[hit]) if hit.any() else np.nan,
                        )
                    )
    for name, records in [("track", rows), ("trackrates", alerts)]:
        pd.DataFrame(records).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)
