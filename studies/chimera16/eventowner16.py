"""Assign historical discharge and step indicators to live territorial contributions.
Compare equal team allocation, real and rotated ownership at fixed team totals.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from prefixfit16 import rules
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def designs(d, h):
    z, pre = features(d, h)
    x = z["clock_linear"]
    k = z["base"].shape[1] - 12
    base = np.delete(x, [k, k + 1], axis=1)
    live = h[:, -1, :, 5] > 0
    m = np.load(OUT / "territorycheck-local.npz")["marginal"]
    shot = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    sound = np.load(OUT / "demosound-local.npz")
    step = sound["events"][:, -4:, :, 1, 0].any(1)
    a = np.stack([shot, step], -1) * live[:, :, None]

    def totals(v):
        return v.reshape(len(d), 2, 5, 2).sum(2)

    def signed(v):
        return v[:, 0].astype(float) - v[:, 1]

    def credit(v):
        return signed(totals(m[:, :, None] * v))

    actual = credit(a)
    np.testing.assert_allclose(actual, x[:, k : k + 2], atol=1e-6)
    counts = totals(a)
    frac = counts / live.reshape(len(d), 2, 5).sum(2)[:, :, None]
    mean = credit(np.repeat(frac, 5, axis=1))
    peer = peer_index(live)
    variants = dict(counts=np.c_[base, signed(counts) / 5], mean=np.c_[base, mean])
    shared = np.c_[base, signed(counts) / 5, mean]
    variants["shared"] = shared
    for name, index in [
        ("owner", np.broadcast_to(np.arange(10), live.shape)),
        ("next", peer),
        ("previous", peer.argsort(1)),
    ]:
        v = a[np.arange(len(d))[:, None], index]
        np.testing.assert_array_equal(totals(v), counts)
        delta = credit(v) - mean
        variants[name] = np.c_[shared, delta]
        if name == "owner":
            variants["shot"] = np.c_[shared, delta[:, 0]]
            variants["step"] = np.c_[shared, delta[:, 1]]
    print("covered", sound["available"][pre].mean(), "dead max", abs(m[~live]).max())
    return variants, pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    w = weights(dev)
    variants, pre = designs(d, h)
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"prefixdrop-{split}-local.npz")
        predictions = {"none": cache["no_events"][[0, 2]], "original": cache["full"][[0, 2]]}
        for name, x in variants.items():
            p = predictions[name] = np.zeros((2, n))
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visits[te] += 1
                for i, sample in enumerate((None, dict(rules(d.iloc[tr]))["decay"])):
                    fit = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr], sample_weight=sample)
                    assert fit.n_iter_.max() < 400
                    p[i, te] = fit.predict_proba(x[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"eventowner-{split}-local.npz", **predictions)
        for i, fit in enumerate(("window", "decay")):
            for name, p in predictions.items():
                loss = (p[i] - y[:n]) ** 2
                for control in ("none", "shared", "next", "previous"):
                    gain = (predictions[control][i] - y[:n]) ** 2 - loss
                    assert not gain[~pre[:n]].any()
                    by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                    keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                    rows.append(
                        dict(
                            split=split,
                            fit=fit,
                            model=name,
                            control=control,
                            omit_two=np.average(gain[keep], weights=w[keep]),
                            **interval(dev, w, gain),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "eventowner.csv", index=False)
    print(
        out[(out.model == "owner") | ((out.control == "none") & out.model.isin(["original", "shared"]))]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
