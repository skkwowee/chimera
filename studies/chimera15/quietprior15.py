"""Audit a quiet-window intercept adjustment against series and deployment controls."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from scipy.special import expit, logit
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development

    dev, _, m = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    prev, groups = windows(d, h)
    quiet = groups["quiet"]
    ten = groups["ten"]
    y = d.win.to_numpy()
    base = m["candidate"]["win"][:, 1].astype(float)
    rows = []
    for suffix in ("", "maps"):
        adjustments = {key: np.zeros(n) for key in ("quiet", "ten", "all", "inverse")}
        for f in range(8):
            tr, te = partition(d, f)
            for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                train = tr[~same[tr]]
                test = te[same[te]] if name else te
                w = round_weights(d.iloc[train])
                for key, mask in [("quiet", quiet), ("ten", ten), ("all", np.ones(len(d), bool))]:
                    a = mask[train]
                    sub = train[a]
                    delta = logit(weights(d.iloc[sub]) @ y[sub]) - logit(np.average(y[sub], weights=w[a]))
                    adjustments[key][test[mask[test]]] = delta
        adjustments["inverse"] = -adjustments["quiet"]
        pred = {k: expit(logit(base) + v) for k, v in adjustments.items()}
        pred["base"] = base
        test = quiet[:n]
        cached = np.load(DEST / f"firstweight{suffix}-local-win.npz")
        np.testing.assert_allclose(pred["quiet"][test], cached["candidate_prior"][test], atol=1e-9)
        np.testing.assert_allclose(pred["quiet"][~test], base[~test], atol=1e-9)
        for group, ix in (("all", np.ones(n, bool)), ("ten", ten[:n]), ("quiet", test)):
            frame = dev[ix]
            w = weights(frame)
            loss = {k: (v[ix] - y[:n][ix]) ** 2 for k, v in pred.items()}
            for key in ("quiet", "ten", "all", "inverse"):
                diff = loss["base"] - loss[key]
                by = pd.Series(w * diff).groupby(frame.series.to_numpy()).sum().to_numpy()
                omit = (diff @ w - by) * len(by) / (len(by) - 1)
                rows.append(
                    dict(
                        split=suffix or "teams",
                        group=group,
                        recipe=key,
                        windows=len(frame),
                        reference=w @ loss["base"],
                        brier=w @ loss[key],
                        omit_min=omit.min(),
                        omit_max=omit.max(),
                        **interval(frame, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "quietprior.csv", index=False)
    print(table.query("recipe=='quiet'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
