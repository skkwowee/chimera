"""Change first-loss direction while preserving event and follow-up probabilities."""

import numpy as np
import pandas as pd
from hazard16 import GROUP, combine
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, sequence, weights
from readyorder16 import builder
from routescore16 import forecast
from sklearn.linear_model import LogisticRegression


def evaluate(split, dev, probs, seq, pairs):
    n = len(dev)
    y = dev.win.to_numpy()
    truth = np.eye(8)[seq[:n]]
    ref = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
    event = ref[:, GROUP].sum((1, 2))
    share = ref[:, GROUP[1]].sum(1) / event
    assert (event > 0).all()
    q = {}
    for key, s in probs.items():
        assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
        z = combine(ref, ref > 0, (np.c_[event, s], ref[:, GROUP]), "side")
        np.testing.assert_allclose(z[:, [0, 7]], ref[:, [0, 7]], atol=1e-12)
        np.testing.assert_allclose(z[:, GROUP].sum((1, 2)), event, atol=1e-12)
        np.testing.assert_allclose(
            z[:, GROUP] / z[:, GROUP].sum(2, keepdims=True),
            ref[:, GROUP] / ref[:, GROUP].sum(2, keepdims=True),
            atol=1e-10,
        )
        q[key] = z
    p, loss = forecast(split, q, np.arange(n), truth)
    probs["counts"] = share
    w = weights(dev)
    ix = np.flatnonzero((seq[:n] >= 1) & (seq[:n] <= 6))
    ct = np.isin(seq[ix], GROUP[1]).astype(int)
    wc = weights(dev.iloc[ix])
    rows = []
    for a, b in pairs:
        for task, frame, wt, l, r, ece in [
            (
                "direction",
                dev.iloc[ix],
                wc,
                (probs[a][ix] - ct) ** 2,
                (probs[b][ix] - ct) ** 2,
                score(probs[b][ix], ct, wc)["ece"],
            ),
            ("sequence", dev, w, loss[a], loss[b], None),
            ("winner", dev, w, (p[a] - y) ** 2, (p[b] - y) ** 2, score(p[b], y, w)["ece"]),
        ]:
            rows.append(
                dict(
                    split=split,
                    task=task,
                    control=a,
                    model=b,
                    windows=len(frame),
                    reference=wt @ l,
                    brier=wt @ r,
                    ece=ece,
                    **interval(frame, wt, l - r),
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    seq = sequence()
    state, full, _ = context(d, h)
    x = builder(h, state, full)["counts"]
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"duelside-{split}-local.npz")
        probs = {}
        for key in data.files:
            q = data[key]
            np.testing.assert_allclose(q.sum((1, 2)), 1, atol=1e-5)
            probs[key] = q[:, 0].sum(1) / q.sum((1, 2))
        probs["logit"] = np.full(n, np.nan)
        for _, _, tr, te in folds(d, split == "maps"):
            a = tr[(seq[tr] >= 1) & (seq[tr] <= 6)]
            model = LogisticRegression(C=0.5, max_iter=300).fit(x[a], np.isin(seq[a], GROUP[1]))
            probs["logit"][te] = model.predict_proba(x[te])[:, 1]
        prior = np.load(OUT / f"fallpair-{split}-local.npz")["actual"]
        probs["pair"] = prior[:, :25].sum(1) / prior.sum(1)
        rows.extend(
            evaluate(
                split,
                dev,
                probs,
                seq,
                [("counts", k) for k in probs]
                + [(k, "own") for k in ("geometry", "peer", "direction", "pair", "logit")],
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "duelscore.csv", index=False)
    print(out[(out.control == "counts") & (out.task != "sequence")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
