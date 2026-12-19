"""Decompose the series-weighted logit shift around each training fold's unweighted mean."""

from math import comb

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def main(opening=False):
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    designs, pre = features(d, h)
    gate = pre[:n].copy()
    if opening:
        from weightbuy16 import gear

        f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
        gate &= gear(f[:, :, 0], f[:, :, 2])[0] >= 1000
        assert gate.sum() == 1974
    z = designs["clock_linear"]
    base = designs["base"].shape[1]
    width = z.shape[1] - base
    j = base - 14
    assert j == 46 + 2 * width
    groups = dict(
        state=np.r_[0:15, 43:46, j + 6 : base],
        interaction=np.arange(15, 43),
        territory=np.r_[46:j, base : z.shape[1]],
        equipment=np.r_[j : j + 2, j + 4 : j + 6],
        shots_steps=np.arange(j + 2, j + 4),
    )
    np.testing.assert_array_equal(np.sort(np.concatenate(list(groups.values()))), np.arange(z.shape[1]))
    groups.pop("state")
    groups.update(
        counts=np.r_[0:4, 45, j + 11 : base],
        health=np.r_[4:8],
        buy=np.r_[8:10, 43:45, j + 8 : j + 11],
        time=np.r_[10:15, j + 6 : j + 8],
    )
    np.testing.assert_array_equal(np.sort(np.concatenate(list(groups.values()))), np.arange(z.shape[1]))
    rows = []
    shares = []
    for split in ("teams", "maps"):
        cached = np.load(OUT / f"clockweights-{split}-local.npz")
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        parts = {key: np.zeros(n) for key in [*groups, "center", "intercept"]}
        raw = np.zeros(n)
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            sw = 1 / d.iloc[tr].groupby("series").series.transform("size").to_numpy()
            fits = []
            for name, sample in [("window", None), ("series", sw / sw.mean())]:
                model = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr], sample_weight=sample)
                np.testing.assert_allclose(model.predict_proba(z[te])[:, 1], cached[name][1, te], atol=1e-9, rtol=0)
                fits.append(model)
            old, new = fits
            raw[te] = old.decision_function(z[te])
            delta = (new.coef_ - old.coef_)[0]
            mean = z[tr].mean(0)
            parts["intercept"][te] = (new.intercept_ - old.intercept_)[0]
            parts["center"][te] = parts["intercept"][te] + mean @ delta
            for key, ix in groups.items():
                parts[key][te] = (z[te][:, ix] - mean[ix]) @ delta[ix]
        full = sum(parts[k] for k in groups) + parts["center"]
        np.testing.assert_allclose(expit(raw[pre[:n]] + full[pre[:n]]), cached["series"][1, pre[:n]], atol=1e-9)
        if opening:
            full[~gate] = 0
            for v in parts.values():
                v[~gate] = 0
        parts["state"] = sum(parts[k] for k in ["counts", "health", "buy", "time"])
        # Exact Shapley allocation of the clipped score change using all subsets of six groups.
        blocks = ["center", "state", "interaction", "territory", "equipment", "shots_steps"]
        m = len(blocks)
        gain_by_set = []
        for mask in range(1 << m):
            shift = sum(parts[k] for bit, k in enumerate(blocks) if mask & (1 << bit))
            p = np.clip(ref + 0.5 * (expit(raw + shift) - expit(raw)), 0, 1)
            gain_by_set.append((ref - y[:n]) ** 2 - (p - y[:n]) ** 2)
        check = np.zeros(n)
        for bit, key in enumerate(blocks):
            gain = sum(
                (gain_by_set[mask + (1 << bit)] - gain_by_set[mask]) / (m * comb(m - 1, mask.bit_count()))
                for mask in range(1 << m)
                if not mask & (1 << bit)
            )
            check += gain
            shares.append(dict(split=split, part=key, **interval(dev, w, gain)))
        np.testing.assert_allclose(check, gain_by_set[-1], atol=1e-12)
        parts.update(
            full=full,
            no_center=full - parts["center"],
            no_state=full - parts["state"],
            no_cues=full - parts["shots_steps"],
            state_center=parts["center"] + parts["state"],
            player=parts["equipment"] + parts["shots_steps"],
        )
        for key, v in parts.items():
            p = np.clip(ref + 0.5 * (expit(raw + v) - expit(raw)), 0, 1)
            np.testing.assert_array_equal(p[~pre[:n]], ref[~pre[:n]])
            loss = (p - y[:n]) ** 2
            gain = (ref - y[:n]) ** 2 - loss
            by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
            keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
            rows.append(
                dict(
                    split=split,
                    part=key,
                    brier=w @ loss,
                    ece=score(p, y[:n], w)["ece"],
                    mean_abs=w @ abs(p - ref),
                    omit_two=np.average(gain[keep], weights=w[keep]),
                    **interval(dev, w, gain),
                )
            )
    if opening:
        recorded = pd.read_csv(OUT / "weightgate.csv").query("gate=='opening' and model=='series'")
        np.testing.assert_allclose(pd.DataFrame(rows).query("part=='full'").gain, recorded.gain, atol=1e-10)
    prefix = "gate" if opening else "weight"
    pd.DataFrame(shares).to_csv(OUT / (prefix + "shares.csv"), index=False)
    pd.DataFrame(rows).to_csv(OUT / (prefix + "parts.csv"), index=False)


if __name__ == "__main__":
    import sys

    main("--opening" in sys.argv)
