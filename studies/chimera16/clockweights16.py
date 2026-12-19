"""Compare fold-local weighting rules on paired clock and base models. Development only."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression


def rules(frame, seed):
    n = len(frame)
    joint = weights(frame) * n
    count = frame.groupby(["series", "demo", "round"]).series.transform("size").to_numpy()
    size = frame.groupby("series").series.transform("size").to_numpy()
    rng = np.random.default_rng(seed)
    within = joint.copy()
    for ix in frame.groupby("series").indices.values():
        within[ix] = rng.permutation(joint[ix])
        np.testing.assert_allclose(within[ix].sum(), joint[ix].sum())
    return dict(
        within=within,
        window=None,
        rounds=1 / count,
        series=1 / size,
        joint=joint,
        shuffle=np.random.default_rng(seed).permutation(joint),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    z, pre = features(d, h)
    first = dev.seconds.eq(dev.groupby(["series", "demo", "round"]).seconds.transform("min")).to_numpy()
    rows = []
    paired = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        ref = np.where(pre[:n], mix["pressure_player"], mix["pressure"])
        clock = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        raw = {}
        visited = np.zeros(n, int)
        for num, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            visited[te] += 1
            for key, sample in rules(d.iloc[tr], 1600 + num).items():
                if sample is not None:
                    sample = sample / sample.mean()
                    np.testing.assert_allclose(sample.sum(), len(tr))
                pair = raw.setdefault(key, np.zeros((2, n)))
                for k, m in enumerate(["base", "clock_linear"]):
                    fit = LogisticRegression(C=0.1, max_iter=400).fit(z[m][tr], y[tr], sample_weight=sample)
                    pair[k, te] = fit.predict_proba(z[m][te])[:, 1]
        np.testing.assert_array_equal(visited, pre[:n])
        for key, (base, timed) in raw.items():
            mask = pre[:n]
            ww = weights(dev[mask])
            for m, prob in enumerate((base, timed)):
                loss = (y[:n][mask] - prob[mask]) ** 2
                gain = (y[:n][mask] - raw["window"][m, mask]) ** 2 - loss
                paired.append(
                    dict(
                        split=split,
                        fit=key,
                        model=["base", "clock"][m],
                        brier=ww @ loss,
                        ece=score(prob[mask], y[:n][mask], ww)["ece"],
                        **interval(dev[mask], ww, gain),
                    )
                )
            replacement = np.clip(ref + 0.5 * (timed - base), 0, 1)
            if key == "window":
                np.testing.assert_allclose(replacement, clock, atol=1e-10, rtol=0)
            for mode, p in dict(
                replace=replacement, shift=np.clip(clock + 0.5 * (timed - raw["window"][1]), 0, 1)
            ).items():
                np.testing.assert_array_equal(p[~pre[:n]], clock[~pre[:n]])
                loss = (p - y[:n]) ** 2
                gain = (clock - y[:n]) ** 2 - loss
                by = pd.Series(gain * w).groupby(dev.series.to_numpy()).sum()
                drop = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        fit=key,
                        mode=mode,
                        brier=w @ loss,
                        ece=score(p, y[:n], w)["ece"],
                        logloss=-w @ np.log(np.where(y[:n], p, 1 - p).clip(1e-7, 1)),
                        first=weights(dev[first]) @ gain[first],
                        omit_two=np.average(gain[drop], weights=w[drop]),
                        vs_incumbent=w @ ((mix["incumbent"] - y[:n]) ** 2 - loss),
                        **interval(dev, w, gain),
                    )
                )
        np.savez(OUT / f"clockweights-{split}-local.npz", **raw)
    pd.DataFrame(paired).to_csv(OUT / "clockraw.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "clockweights.csv", index=False)


if __name__ == "__main__":
    main()
