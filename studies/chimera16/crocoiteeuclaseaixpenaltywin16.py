"""Separate tactical supervision from penalty changes and nonlinear state features."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclasecalicofit16 import fit
from crocoiteeuclasequiverscore16 import OUT, compare, store
from scipy.special import expit


def predict(z, y, masks, pen=20):
    x = np.c_[np.ones(len(y)), z]
    w = fit(x, y, np.arange(len(y)), masks.astype(float), True, pen=pen)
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
        for outer in np.unique(te):
            train = tr[outer]
            take = te == outer
            masks = np.vstack([train] + [train & (inner != s) for s in range(4)])
            select = np.where(train, inner + 1, 0)
            assert not masks[select, j].any() and not masks[:, ~train].any()
            rng = np.random.default_rng(390 + outer)
            permutation = j.copy()
            for block in range(4):
                ids = j[train & (inner == block)]
                permutation[ids] = rng.permutation(ids)
            assert (masks[:, permutation] == masks).all()

            def stage(labels, masks=masks, select=select):
                return np.stack([predict(base, y, masks)[select, j] for y in labels.T], 1)

            gap = base[:, 0] - base[:, 1]
            hp_gap = base[:, 2] - base[:, 3]
            time = base[:, 4]
            interactions = np.c_[gap * time, hp_gap * time, gap * abs(gap)]
            models = dict(
                state=base,
                tactic=np.c_[base, stage(targets)],
                shuffle=np.c_[base, stage(targets[permutation])],
                linear=np.c_[base, gap, hp_gap, gap + hp_gap],
                interaction=np.c_[base, interactions],
            )
            for pen in (2, 20, 80):
                for name, x in models.items():
                    pred.setdefault((pen, name), np.full(len(j), np.nan))[take] = predict(x, win, train[None], pen)[
                        0, take
                    ]
        assert np.isfinite(list(pred.values())).all()
        for pen in (2, 20, 80):
            vals = {name: np.c_[(pred[pen, name] - win) ** 2] for name in models}
            vals["original"] = np.c_[(pred[20, "state"] - win) ** 2]
            pairs = [("tactic", name) for name in models if name != "tactic"] + [(name, "original") for name in models]
            compare(rows, d, r, r >= 0, lag, "pen" + str(pen), k[:-1], vals, pairs, ["round"])
        print(k, flush=True)


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows = []
    with np.load(store("land")) as a:
        for lag in (0, 16):
            test(a, b, d, src, n, lag, rows)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixpenaltywin.csv", index=False, float_format="%.10f")
