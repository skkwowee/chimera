"""Fold-local preplant prefix training. Reverse ranking is a train-only duration control."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression


def rules(frame):
    keys = ["series", "demo", "round"]
    rank = frame.groupby(keys).seconds.rank(method="first").to_numpy()
    count = frame.groupby(keys).series.transform("size").to_numpy()
    series = frame.series.to_numpy()
    for name, raw in dict(
        first4=rank <= 4,
        last4=rank > count - 4,
        decay=1 / rank,
        reverse=1 / (1 + count - rank),
        first8=rank <= 8,
        flat=np.ones(len(rank)),
    ).items():
        total = pd.Series(raw).groupby(series).transform("sum").to_numpy()
        sample = raw / total
        yield name, sample / sample.mean()


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    z, pre = features(d, h)
    x = z["clock_linear"]
    rows = []
    for split in ("teams", "maps"):
        clock = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        prior = np.load(OUT / f"clockweights-{split}-local.npz")
        raw = {}
        visits = np.zeros(n, int)
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            visits[te] += 1
            assert not np.intersect1d(tr, te).size
            for name, sample in rules(d.iloc[tr]):
                fit = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr], sample_weight=sample)
                assert fit.n_iter_.max() < 400
                raw.setdefault(name, np.zeros(n))[te] = fit.predict_proba(x[te])[:, 1]
        np.testing.assert_array_equal(visits, pre[:n])
        np.testing.assert_allclose(raw["flat"], prior["series"][1], atol=1e-9)
        np.savez(OUT / f"prefixfit-{split}-local.npz", **raw)
        for name, pred in raw.items():
            for ref in ("series", "window"):
                p = np.clip(clock + 0.5 * (pred - prior[ref][1]), 0, 1)
                np.testing.assert_array_equal(p[~pre[:n]], clock[~pre[:n]])
                loss = (y[:n] - p) ** 2
                gain = (clock - y[:n]) ** 2 - loss
                by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                t = dev.seconds.to_numpy()
                rows.append(
                    dict(
                        split=split,
                        fit=name,
                        reference=ref,
                        brier=w @ loss,
                        ece=score(p, y[:n], w)["ece"],
                        early=w @ (gain * (t < 40)),
                        middle=w @ (gain * ((t >= 40) & (t < 80))),
                        late=w @ (gain * (t >= 80)),
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(dev, w, gain),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "prefixfit.csv", index=False)


if __name__ == "__main__":
    main()
