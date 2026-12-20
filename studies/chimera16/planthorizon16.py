"""Nested timing sensitivity for plant and no-plant endings on development."""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantbridge16 import predict
from plantcall16 import features
from plantcompete16 import labels
from plantvision16 import cues

HORIZONS = (5, 10, 20, 40)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, _, xs = features(d, h)
    f = d.iloc[ix].reset_index(drop=True)
    use = ix[ix < len(dev)]
    win = f.win.to_numpy()
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(win[: len(use)], y[use])
    delay = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    end = round_limits(d)[ix] / 64
    labs = {s: np.select([delay <= s, end <= s], [1, 2], default=0) for s in HORIZONS}
    np.testing.assert_array_equal(labs[20], labels(d, ix))
    x = np.c_[xs["full"], cues(d, h, ix)["team"]]
    direct = np.c_[designs(d, h)[0]["step"][ix], x]
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            g = pd.factorize(f.series.iloc[a], sort=True)[0] % 3
            parts = [(a[g != k], a[g == k]) for k in range(3)] + [(a, b)]
            for train, test in parts:
                assert not set(f.series.iloc[train]) & set(f.series.iloc[test])

            def record(key, v, b=b, pred=pred):
                dst = pred.setdefault(key, np.full(len(use), np.nan))
                assert np.isnan(dst[b]).all()
                dst[b] = v

            record("direct", predict(direct, win, a, b)[:, 1])
            for s, lab in labs.items():
                p = np.full((len(ix), 3), np.nan)
                for train, test in parts:
                    p[test] = predict(x, lab, train, test)
                record(f"p{s}", p[b, 1])
                record(f"e{s}", p[b, 2])
                variants = dict(plant=p[:, 1], end=p[:, 2], both=p[:, 1:])
                if s == 20:
                    variants["logits"] = np.log(p[:, 1:] / p[:, 0:1])
                    for j, key in [(1, "bp"), (2, "be")]:
                        q = np.full(len(ix), np.nan)
                        for train, test in parts:
                            q[test] = predict(x, lab == j, train, test)[:, 1]
                        variants[key] = q
                    variants["binary"] = np.c_[variants["bp"], variants["be"]]
                for key, z in variants.items():
                    record(f"{key}{s}", predict(np.c_[direct, z], win, a, b)[:, 1])
        assert all(np.isfinite(v).all() for v in pred.values())
        check = np.load(OUT / f"plantfactor-{split}-local.npz")
        np.testing.assert_allclose(pred["both20"], check["full_ww"], atol=1e-8)
        np.testing.assert_allclose(pred["direct"], check["direct_w"], atol=1e-8)
        np.savez(OUT / f"planthorizon-{split}-local.npz", **pred)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        for s in HORIZONS:
            pairs = [("plant", "direct"), ("end", "direct"), ("both", "direct"), ("both", "plant"), ("both", "end")]
            if s == 20:
                pairs.extend(
                    [
                        ("both", "logits"),
                        ("both", "binary"),
                        ("binary", "bp"),
                        ("binary", "be"),
                        ("bp", "direct"),
                        ("be", "direct"),
                    ]
                )
            else:
                pairs.append(("both", "both20"))
            for key, ctrl in pairs:
                p = pred[f"{key}{s}"]
                q = pred[ctrl if ctrl in ("direct", "both20") else f"{ctrl}{s}"]
                gain = np.zeros(len(dev))
                gain[use] = (q - y[use]) ** 2 - (p - y[use]) ** 2
                adj = ref.copy()
                adj[use] = np.clip(ref[use] + 0.5 * (p - q), 0, 1)
                transfer = interval(dev, w, (ref - y) ** 2 - (adj - y) ** 2)
                rows.append(
                    dict(
                        split=split,
                        seconds=s,
                        model=key,
                        control=ctrl,
                        **interval(dev, w, gain),
                        **{"transfer_" + k: t for k, t in transfer.items()},
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "planthorizon.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
