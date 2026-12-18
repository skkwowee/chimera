"""Decompose a defensive route correction through predicted plant and conditional results."""

import numpy as np
import pandas as pd
from forkscore16 import build
from history16 import OUT, development, folds, load_forecasts
from navscore16 import correction, health
from order16 import interval, score, sequence, weights
from plantvalue16 import future_plant
from routescore16 import forecast
from sklearn.linear_model import LogisticRegression


def incumbent(d, h, n, split):
    base = forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
    post = np.load(OUT / f"navvictim-{split}-local.npz")["ix"]
    base[post] = np.clip(base[post] + correction(d, h, split, post), 0, 1)
    return base


def inputs(d, h):
    ix, x = build(d, h)
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    r = np.arange(len(ix))
    order = z[r, :, c, 0].argsort(1)
    a = z[r[:, None], order]
    live = h[ix, -1, 5:, 5] > 0
    carrier = a[r, :, c, 0]
    ts = x["carrier"][:, [-2, -6]][:, ::-1]

    def fields(ct):
        p = np.exp(-ct / 700) * live[:, None]
        nearest = np.where(live[:, None], ct, np.inf).min(2)
        return np.stack([p.sum(2), p.max(2), (nearest - carrier).clip(-1500, 1500) / 1000, p.sum(2) * ts / 5], axis=2)

    v = fields(a[:, :, 5:, 0])
    np.testing.assert_allclose(v.reshape(len(ix), -1), x["position"][:, [-12, -11, -10, -9, -4, -3, -2, -1]])
    base = x["carrier"]
    variants = {
        "carrier": base,
        "near": np.c_[base, v[:, 0]],
        "far": np.c_[base, v[:, 1]],
        "both": np.c_[base, v.reshape(len(ix), -1)],
    }
    for name, ct in [("reverse", a[:, ::-1, 5:, 0]), ("straight", a[:, :, 5:, 1])]:
        variants[name] = np.c_[base, fields(ct).reshape(len(ix), -1)]
    return ix, variants


def fit(z, y, a, b):
    model = LogisticRegression(C=0.25, max_iter=500).fit(z[a], y[a])
    return model.predict_proba(z[b])[:, 1]


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = inputs(d, h)
    test = ix[ix < n]
    win = d.win.to_numpy()[ix]
    plant = (np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool))[ix]
    rows = []
    for split in ("teams", "maps"):
        base = incumbent(d, h, n, split)
        raw = {k: np.full(len(test), np.nan) for k in x}
        cond = {k: np.full((len(test), 3), np.nan) for k in ("carrier", "both")}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(tr, te).size
            for key, z in x.items():
                raw[key][b] = fit(z, win, a, b)
                if key in cond:
                    cond[key][b, 0] = fit(z, plant, a, b)
                    cond[key][b, 1] = fit(z, win, a & ~plant, b)
                    cond[key][b, 2] = fit(z, win, a & plant, b)

        def mix(k, v, cond=cond):
            p = cond[k][:, 0]
            return (1 - p) * cond[v][:, 1] + p * cond[v][:, 2]

        shift = {k: s - raw["carrier"] for k, s in raw.items()}
        null = mix("carrier", "carrier")
        shift.update(
            mixture=mix("both", "both") - null, rate=mix("both", "carrier") - null, value=mix("carrier", "both") - null
        )
        shift["no_plant"] = (1 - cond["carrier"][:, 0]) * (cond["both"][:, 1] - cond["carrier"][:, 1])
        shift["planted"] = cond["carrier"][:, 0] * (cond["both"][:, 2] - cond["carrier"][:, 2])
        np.testing.assert_allclose(shift["value"], shift["no_plant"] + shift["planted"], atol=1e-10)
        p = {}
        for k, v in shift.items():
            assert np.isfinite(v).all()
            p[k] = base.copy()
            p[k][test] = np.clip(base[test] + 0.5 * v, 0, 1)
        np.savez(OUT / f"forkmix-{split}-local.npz", ix=test, **p)
        for scope, idx in [("all", np.arange(n)), ("eligible", test)]:
            f = dev.iloc[idx]
            w = weights(f)
            y = f.win.to_numpy()
            for a, b in [("carrier", k) for k in p if k != "carrier"] + [
                (k, "both") for k in ("near", "far", "straight", "reverse", "mixture")
            ]:
                u = (p[a][idx] - y) ** 2
                v = (p[b][idx] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        control=a,
                        model=b,
                        windows=len(idx),
                        reference=w @ u,
                        brier=w @ v,
                        ece=score(p[b][idx], y, w)["ece"],
                        **interval(f, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "forkmix.csv", index=False)


if __name__ == "__main__":
    main()
