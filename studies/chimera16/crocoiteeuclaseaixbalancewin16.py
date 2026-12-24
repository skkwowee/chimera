"""Development postplant first wound, nested net casualties and linked trade forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclasecalicofit16 import fit
from crocoiteeuclasequiverscore16 import OUT, compare, store
from scipy.special import expit


def predict(z, y, masks):
    x = np.c_[np.ones(len(y)), z]
    w = fit(x, y, np.arange(len(y)), masks.astype(float), True, pen=20)
    return expit(w @ x.T)


def test(a, b, d, src, n, lag, rows):
    keep = np.flatnonzero((a["lag"] == lag) & np.isin(a["r"], n["r"]))
    keep = keep[np.argsort(a["tick"][keep], kind="stable")]
    r, idx = np.unique(a["r"][keep], return_index=True)
    i = keep[idx]
    lookup = dict(zip(n["r"], src, strict=True))
    _, idx, inv = np.unique(n["r"], return_index=True, return_inverse=True)
    for _, m, f in folds(b, src):
        assert (f[idx[inv]] == f).all() and (m[:, idx[inv]] == m).all()
    j = np.arange(len(i))
    pose = a["pose"][i].astype(float)
    hp = pose[:, -1, :, 0].clip(0) / 100
    alive = hp > 0
    g, v = a["g"][i], a["v"][i]
    assert (alive[j, g] & alive[j, v]).all()

    def count(x):
        return x.reshape(len(i), 2, 5).sum(2)

    base = np.c_[count(alive), count(hp), a["now"][i] / 640, g // 5]
    cue = a["cues"][i].sum(1)
    speed = np.linalg.norm(pose[:, -1, :, 2:5] - pose[:, -2, :, 2:5], axis=2) / 32

    def actor(s):
        mate = (np.arange(10) // 5 == s[:, None] // 5) & alive & (np.arange(10) != s[:, None])
        dist = np.linalg.norm(pose[:, -1, :, 2:5] - pose[j, -1, s, None, 2:5], axis=2)
        return np.c_[hp[j, s], speed[j, s], cue[j, s], (mate * np.exp(-dist / 800)).sum(1)]

    def swap(s):
        alt = s.copy()
        for step in range(4, 0, -1):
            other = s // 5 * 5 + (s + step) % 5
            alt = np.where(alive[j, other], other, alt)
        return alt

    def design(p, q):
        dist = np.linalg.norm(pose[j, -1, p, 2:5] - pose[j, -1, q, 2:5], axis=1)
        return np.c_[base, actor(p), actor(q), np.log1p(dist)]

    real = design(g, v)
    fake = design(swap(g), swap(v))
    losses = count((a["lost"][i] <= 128) & alive)
    net = losses[:, 1] - losses[:, 0]
    targets = np.c_[net > 0, net < 0, a["trade"][i]].astype(float)
    win = d.win.to_numpy()[r].astype(float)
    series = np.unique(d.series.to_numpy()[r], return_inverse=True)[1]
    inner = np.random.default_rng(981).permutation(series.max() + 1)[series] % 4
    print(lag, len(i), targets.sum(0), flush=True)
    for k, tr, te in folds(b, np.array([lookup[x] for x in r])):
        assert not tr[te, j].any()
        pred = {}
        aux = {}
        for outer in np.unique(te):
            train = tr[outer]
            take = te == outer
            masks = np.vstack([train] + [train & (inner != s) for s in range(4)])
            select = np.where(train, inner + 1, 0)
            assert not masks[select, j].any() and not masks[:, ~train].any()

            def stage(x, masks=masks, select=select):
                return np.stack([predict(x, y, masks)[select, j] for y in targets.T], 1)

            actual, wrong, plain = stage(real), stage(fake), stage(base)
            for name, val in dict(actual=actual, wrong=wrong, plain=plain).items():
                aux.setdefault(name, np.full_like(targets, np.nan))[take] = val[take]
            models = dict(
                state=base,
                direct=real,
                swap=fake,
                net=np.c_[base, actual[:, :2]],
                full=np.c_[base, actual],
                wrong=np.c_[base, wrong],
                plain=np.c_[base, plain],
                both=np.c_[real, actual],
            )
            for name, x in models.items():
                pred.setdefault(name, np.full(len(j), np.nan))[take] = predict(x, win, train[None])[0, take]
        assert np.isfinite(list(pred.values())).all() and np.isfinite(list(aux.values())).all()
        compare(
            rows,
            d,
            r,
            r >= 0,
            lag,
            "first",
            k[:-1],
            {name: (val - targets) ** 2 for name, val in aux.items()},
            [("actual", "wrong"), ("actual", "plain")],
            ["t_advantage", "ct_advantage", "trade"],
        )
        pairs = [
            ("direct", "state"),
            ("direct", "swap"),
            ("net", "state"),
            ("full", "state"),
            ("full", "wrong"),
            ("full", "plain"),
            ("plain", "state"),
            ("full", "net"),
            ("both", "direct"),
        ]
        compare(
            rows,
            d,
            r,
            r >= 0,
            lag,
            "first",
            k[:-1],
            {name: np.c_[(val - win) ** 2] for name, val in pred.items()},
            pairs,
            ["round"],
        )
        print(k, flush=True)


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows = []
    with np.load(store("land")) as a:
        for lag in (0, 16):
            test(a, b, d, src, n, lag, rows)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixbalancewin.csv", index=False, float_format="%.10f")
