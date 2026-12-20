"""Does respecting the 115s boundary transfer to winner prediction?"""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantbridge16 import predict
from plantcall16 import features
from plantcompete16 import labels
from planthazard16 import limit
from plantvision16 import cues


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, _, xs = features(d, h)
    f = d.iloc[ix].reset_index(drop=True)
    use = ix[ix < len(dev)]
    win = f.win.to_numpy()
    y = dev.win.to_numpy()
    x = np.c_[xs["full"], cues(d, h, ix)["team"]]
    flags = f.seconds.to_numpy()[:, None] + np.arange(5, 21, 5) >= 115
    z = np.c_[x, flags]
    base = designs(d, h)[0]["step"][ix]
    lab = labels(d, ix)
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        check = np.load(OUT / f"planthazard-{split}-local.npz")
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            g = pd.factorize(f.series.iloc[a], sort=True)[0] % 3
            variants = {"direct": np.c_[base, x], "clock": np.c_[base, z]}
            for key, design in [("direct", x), ("clock", z)]:
                p = np.zeros((len(ix), 3))
                for train, test in [(a[g != k], a[g == k]) for k in range(3)] + [(a, b)]:
                    assert not set(f.series.iloc[train]) & set(f.series.iloc[test])
                    p[test] = predict(design, lab, train, test)
                fixed = limit(p, flags[:, 3], "end")
                np.testing.assert_allclose(fixed[b], check[key + "_end"][b])
                variants[key + "_raw"] = np.c_[variants[key], p[:, 1:]]
                variants[key + "_end"] = np.c_[variants[key], fixed[:, 1:]]
            for name, featureset in variants.items():
                arr = pred.setdefault(name, np.full(len(use), np.nan))
                assert np.isnan(arr[b]).all()
                arr[b] = predict(featureset, win, a, b)[:, 1]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.testing.assert_allclose(pred["direct_raw"], np.load(OUT / f"plantfactor-{split}-local.npz")["full_ww"])
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        for key, ctrl in [
            ("clock", "direct"),
            ("direct_end", "direct_raw"),
            ("clock_end", "clock_raw"),
            ("clock_end", "clock"),
            ("clock_end", "direct_raw"),
            ("direct_end", "direct"),
        ]:
            p, q = pred[key], pred[ctrl]
            gain = np.zeros(len(dev))
            gain[use] = (q - y[use]) ** 2 - (p - y[use]) ** 2
            adj = ref.copy()
            adj[use] = np.clip(ref[use] + 0.5 * (p - q), 0, 1)
            transfer = interval(dev, w, (ref - y) ** 2 - (adj - y) ** 2)
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    **interval(dev, w, gain),
                    **{"transfer_" + k: t for k, t in transfer.items()},
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hazardwinner.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
