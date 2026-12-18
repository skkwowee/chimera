"""Forecast the loss of a sole nearby defender by death or withdrawal."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index
from splitrace16 import build


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, state, x = build(d, h)
    # Eligibility uses only current route distances. Linkage enters only for fitting and diagnostics.
    now = x["state"][:, :5, state.shape[1] + 1] * 2000
    sole = live & (now <= 750)
    eligible = sole.sum(1) == 1
    anchor = sole.argmax(1)
    data = np.load(OUT / "splitall-local.npz")
    a = np.searchsorted(ix, data["use"])
    np.testing.assert_allclose(now[a], data["before"][:, 0], atol=0.001)
    empty = ~((data["after"][:, 0] <= 750) & data["live"]).any(1)
    alive = data["live"][np.arange(len(a)), anchor[a]]
    y = np.full(len(ix), -1)
    y[a] = np.where(empty, np.where(alive, 1, 2), 0)
    perm = peer_index(h[ix, -1, :, 5] > 0)[:, 5:] - 5
    r = np.arange(len(ix))
    other = perm[r, anchor]
    local = x["state"][r, anchor]
    behavior = x["cue"][:, :, local.shape[1] :]
    fields = dict(base=local, actual=np.c_[local, behavior[r, anchor]], peer=np.c_[local, behavior[r, other]])
    q = np.flatnonzero(eligible & (ix < len(dev)))
    use = q[y[q] >= 0]
    win = d.win.to_numpy()[ix]
    rows = []
    for split in ("teams", "maps"):
        p = {k: np.full((len(ix), 3), np.nan) for k in fields}
        values = np.full((len(ix), 3), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.flatnonzero(eligible & (y >= 0) & np.isin(ix, tr))
            test = np.flatnonzero(eligible & np.isin(ix, te))
            if not len(test):
                continue
            for k, v in fields.items():
                p[k][test] = LogisticRegression(C=0.1, max_iter=400).fit(v[train], y[train]).predict_proba(v[test])
            reg = LogisticRegression(C=0.15, max_iter=400).fit(np.c_[local[train], np.eye(3)[y[train]]], win[train])
            for j in range(3):
                values[test, j] = reg.predict_proba(np.c_[local[test], np.tile(np.eye(3)[j], (len(test), 1))])[:, 1]
        base = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for k in ("base", "peer"):
            for task in ("leave", "dead", "win"):
                if task == "win":
                    f = dev
                    v = base.copy()
                    v[ix[q]] = (v[ix[q]] + 0.5 * ((p["actual"][q] - p[k][q]) * values[q]).sum(1)).clip(0, 1)
                    u = base
                    truth = dev.win.to_numpy()
                else:
                    f = dev.iloc[ix[use]]
                    j = 1 if task == "leave" else 2
                    u, v, truth = p[k][use, j], p["actual"][use, j], (y[use] == j).astype(float)
                w = weights(f)
                a, b = (u - truth) ** 2, (v - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=k,
                        n=len(w),
                        positive=truth.sum(),
                        baseline=w @ a,
                        brier=w @ b,
                        ece=score(v, truth, w)["ece"],
                        **interval(f, w, a - b),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "splitvacancy.csv", index=False)


if __name__ == "__main__":
    main()
