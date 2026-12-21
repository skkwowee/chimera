"""Repeat the site imbalance comparison with common team, event and map exclusions.

Direct forecasts on preplant snapshots only. Hold out every series once
in both development pools. No ensemble outputs are used for fitting.
Use the same rich state as presswin16 without reusing its predictions.
Probe whether an estimated response to a change in site pressure helps
beyond current pressure. Prior pressure uses current survivors at -2s
and the current target site. No planned destination is observed.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from presswin16 import design, weights
from sklearn.linear_model import LogisticRegression


def inputs(d, h):
    pre, state, z = design(d, h)
    r = np.flatnonzero(pre)
    with np.load(OUT / "pressgrid-local.npz") as f:
        p = np.exp(-f["dist"][r, ..., 0].astype(float) / 1200) * f["live"][r, None, None]
    t = p[:, :, :, :5].sum(3)
    ct = p[:, :, :, 5:].sum(3)
    site = t[:, :, -1].argmax(1)
    index = np.arange(len(r))
    late = 3 * np.exp(-np.maximum(115 - d.seconds.to_numpy()[r], 0) / 30)

    def diff(x):
        return (x[index, site] - x[index, 1 - site]) * late[:, None]

    a, b = diff(t), diff(ct)
    np.testing.assert_allclose((a - b)[:, -1], z["contrast"][r, 0], atol=1e-7)
    # Check if the first second of T progress is met by more CT
    # commitment in the second one. The reversed order is a control.
    da, db = np.diff(a, axis=1), np.diff(b, axis=1)
    moves = np.c_[da, db]
    early, late_ct = da[:, 0].clip(0), db[:, 1]
    rev = da[:, 1].clip(0) * db[:, 0]
    match = early * late_ct
    models = {k: z[k][r] for k in ["simple", "contrast", "opposite", "reverse", "weighted"]}
    models["prior"] = (a - b)[:, :1]
    models["moves"] = np.c_[models["weighted"], moves]
    models["reply"] = np.c_[models["moves"], match * 4]
    models["backward"] = np.c_[models["moves"], rev * 4]
    return r, state[r], models


def run(d, h, n):
    r, state, models = inputs(d, h)
    y = d.win.to_numpy()[r]
    raw = {k: np.full(len(r), np.nan) for k in ["base", *models]}
    seen = np.zeros(len(r), bool)
    for i, (a, b) in enumerate(partners(d, r, n, "both", True)):
        assert not seen[b].any()
        seen[b] = True
        train, test = state[a], state[b]
        for key in raw:
            x, v = (train, test) if key == "base" else (np.c_[train, models[key][a]], np.c_[test, models[key][b]])
            fit = LogisticRegression(C=0.1, solver="newton-cholesky", tol=1e-6, max_iter=60).fit(x, y[a])
            assert fit.n_iter_.max() < 60
            raw[key][b] = fit.predict_proba(v)[:, 1]
        if i % 10 == 0:
            print(i, seen.sum(), flush=True)
    assert seen.all() and all(np.isfinite(q).all() for q in raw.values())
    np.savez(OUT / "pressmatch-local.npz", r=r, **raw)
    return r, raw


def compare(d, y, p, q, w):
    gain = (p - y) ** 2 - (q - y) ** 2
    row = dict(n=len(d), base=w @ ((p - y) ** 2), brier=w @ ((q - y) ** 2), gain=w @ gain)
    for group in ["series", "event", "map"]:
        code = pd.factorize(d[group])[0]
        mass = np.bincount(code, w)
        z = np.bincount(code, w * gain)
        m = len(z)
        row[group + "_n"] = m
        row[group + "_up"] = (z > 0).sum()
        row[group + "_omit_min"] = ((z.sum() - z) / (1 - mass)).min()
        if group != "map":
            draws = np.random.default_rng(1515).multinomial(m, np.ones(m) / m, size=10000)
            row[group + "_low"], row[group + "_high"] = np.quantile((draws @ z) / (draws @ mass), [0.025, 0.975])
    return row


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, raw = run(d, h, n)
    y = d.win.to_numpy()[r]
    rows = []
    sec = d.seconds.to_numpy()[r]
    for scope, mask in dict(
        all=r >= 0, core=r < n, extra=r >= n, early=sec < 40, mid=(sec >= 40) & (sec < 70), late=sec >= 70
    ).items():
        frame = d.iloc[r[mask]]
        w = weights(frame)
        for key in raw:
            ref = {"reply": "moves", "backward": "moves", "moves": "weighted", "prior": "contrast"}.get(key, "base")
            if key == "base":
                continue
            controls = [ref]
            if key in ("weighted", "contrast", "opposite"):
                controls += ["simple"]
            if key == "contrast":
                controls += ["reverse"]
            if key == "reply":
                controls += ["backward"]
            for ctrl in controls:
                row = compare(frame, y[mask], raw[ctrl][mask], raw[key][mask], w)
                rows.append(dict(scope=scope, model=key, ref=ctrl, **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pressmatch.csv", index=False)
    print(df.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
