"""How much does knowing which CT shifts help beyond knowing the direction?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from splitrace16 import build


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, state, x = build(d, h)
    label = np.load(OUT / "splitfuture-local.npy")
    y = d.win.to_numpy()[ix]
    test = ix[ix < len(dev)]
    n = len(test)
    groups = np.eye(4)[np.r_[np.zeros(5, int), np.ones(5, int), 2, 3]]
    site = np.broadcast_to(groups, (len(ix), 12, 4))
    # Cutoff-only features of each potential responder, repeated for the two directions.
    attr = x["motion"][:, :, state.shape[1] :]
    health = h[ix, -1, 5:, 5] / 100
    centered = health - health.sum(1, keepdims=True) / live.sum(1, keepdims=True).clip(min=1)
    attr = np.dstack([attr, np.tile(centered, (1, 2))])
    link = np.pad(attr, ((0, 0), (0, 2), (0, 0)))
    common = np.broadcast_to(state[:, None, :], (len(ix), 12, state.shape[1]))
    base = np.dstack([common, site])
    full = np.dstack([base, link, link * site[:, :, :1]])
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"splitrace-{split}-local.npz")
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        values = np.full((n, 12), np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            reg = LogisticRegression(C=0.15, max_iter=500).fit(full[a, label[a]], y[a])
            values[b] = reg.predict_proba(full[b].reshape(-1, full.shape[2]))[:, 1].reshape(-1, 12)
        pairs = [("given_future", p["value"][np.arange(n), label[:n]], values[np.arange(n), label[:n]])]
        for control in ("state", "motion", "peer", "shuffle"):
            actual = p["cue"]
            alt = p[control].copy()
            for sl in (slice(0, 5), slice(5, 10)):
                alt[:, sl] *= actual[:, sl].sum(1, keepdims=True) / alt[:, sl].sum(1, keepdims=True).clip(min=1e-30)
            alt[:, 10:] = actual[:, 10:]
            np.testing.assert_allclose(alt @ groups, actual @ groups, atol=1e-6)
            change = ((actual - alt) * values).sum(1)
            after = ref.copy()
            after[test] = (ref[test] + 0.5 * change).clip(0, 1)
            pairs.append((control, ref, after))
        for name, u, v in pairs:
            f = dev.iloc[test] if name == "given_future" else dev
            w = weights(f)
            outcome = f.win.to_numpy()
            a = (u - outcome) ** 2
            b = (v - outcome) ** 2
            rows.append(
                dict(
                    split=split,
                    control=name,
                    n=len(u),
                    baseline=w @ a,
                    brier=w @ b,
                    ece=score(v, outcome, w)["ece"],
                    shift=w @ abs(v - u),
                    **interval(f, w, a - b),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "splitvalue.csv", index=False)


if __name__ == "__main__":
    main()
