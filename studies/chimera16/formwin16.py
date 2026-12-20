"""Separate teammate spacing and shooter facing in direct preplant T-win refits."""

import numpy as np
import pandas as pd
from formaim16 import features as aim
from formrange16 import features as ranges
from formspread16 import features as spread
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from peekstopwin16 import inputs
from sklearn.linear_model import LogisticRegression


def design(d, h):
    cache = np.load(OUT / "focuswall-local.npz")
    r, j = cache["r"], cache["j"]

    def pool(a):
        a = np.asarray(a).reshape(len(r), -1)
        g = np.zeros((len(d), 2, 5, a.shape[1]))
        g[r, j // 5, j % 5] = a
        return np.c_[g.sum(2).reshape(len(d), -1) / 5, g.max(2).reshape(len(d), -1)]

    z, pre = inputs(d, h)
    state = np.c_[z["stop"], pool(np.ones(len(r)))]
    wide = np.c_[state, spread(h)]
    v = aim(h, r, j)
    space = np.c_[wide, pool(v["spacing"])]
    f = ranges(h, r, j)
    np.testing.assert_allclose(f["ray2000"], cache["raw"][:, 3])
    variants = dict(state=state, wide=wide, space=space)
    for k, x in f.items():
        variants[k] = np.c_[state, pool(x)]
    variants["controlled"] = np.c_[space, pool(f["ray2000"])]
    for k in ("facing", "earlier", "rotated", "wrongslot"):
        variants[k] = np.c_[space, pool(v[k])]
    return variants, pre, np.bincount(r, minlength=len(d)) > 0


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    variants, pre, active = design(d, h)
    truth = d.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        pred = {k: np.full(n, np.nan) for k in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = tr[pre[tr]], te[pre[te]]
            if not len(b):
                continue
            assert not set(d.series.iloc[a]) & set(d.series.iloc[b])
            for k, m in variants.items():
                fit = LogisticRegression(C=0.1, max_iter=500).fit(m[a], truth[a])
                assert fit.n_iter_.max() < 500 and np.isnan(pred[k][b]).all()
                pred[k][b] = fit.predict_proba(m[b])[:, 1]
        assert all(np.array_equal(np.isfinite(p), pre[:n]) for p in pred.values())
        np.savez(OUT / f"formwin-{split}-local.npz", **pred)
        pairs = (
            [(k, "state") for k in variants if k != "state"]
            + [("space", "wide"), ("controlled", "space")]
            + [("facing", k) for k in ("space", "earlier", "rotated", "wrongslot")]
            + [("ray2000", k) for k in ("isotropic", "opposite", "nearest")]
            + [("ray" + str(t), "side" + str(t)) for t in (1000, 1500, 2000, 3000, 4000)]
        )
        for k, ctrl in pairs:
            p, q = pred[k], pred[ctrl]
            y = truth[:n]
            change = np.where(pre[:n], p - q, 0)
            diff = np.where(pre[:n], (q - y) ** 2 - (p - y) ** 2, 0)
            adj = np.clip(ref + 0.5 * change, 0, 1)
            gain = (ref - y) ** 2 - (adj - y) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    control=ctrl,
                    active=(active[:n] & pre[:n]).sum(),
                    on=w @ (diff * active[:n]),
                    off=w @ (diff * ~active[:n]),
                    **interval(dev, w, diff),
                    **{"transfer_" + key: val for key, val in interval(dev, w, gain).items()},
                )
            )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formwin.csv", index=False)
    print(
        out.query("model in ['ray2000','facing','controlled','wide','space','nearest','isotropic']")[
            ["split", "model", "control", "gain", "lower", "upper", "improved", "transfer_gain"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
