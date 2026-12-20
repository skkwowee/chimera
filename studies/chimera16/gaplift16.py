"""Can an out-of-series opening forecast improve the full replay forecast?

Carry the change in fitted log odds from the opening for at most 10 s.
The only labels used to fit this change are from the outer training fold.
Do not train on the incumbent, candidate or their test errors. Retain the
original full-series weighting, including untouched snapshots. Paired
fixed-prediction intervals are exploratory after many development screens.
"""

import numpy as np
import pandas as pd
from finalaudit16 import losses, metrics
from gapcross16 import components
from gaprefit16 import OUT, LogisticRegression, StandardScaler, design, development, folds, load_forecasts
from gaptriad16 import triads
from order16 import interval, weights
from scipy.special import expit, logit


def references(split, y, w):
    old = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
    phase = np.load(OUT / f"phasepatch-{split}-local.npz")["combined"]
    buy = np.load(OUT / f"freezescore-{split}-local.npz")
    early = np.load(OUT / f"prefixfit-{split}-local.npz")["decay"]
    equal = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
    combo = np.clip(phase + 0.5 * (buy["freeze_weapons"] - buy["both"]), 0, 1)
    candidate = np.clip(combo + 0.5 * (early - equal), 0, 1)
    row = pd.read_csv(OUT / "finalaudit.csv").query("split==@split and scope=='overall'").iloc[0]
    for p, target in [(old, row.ref_brier), (candidate, row.brier)]:
        np.testing.assert_allclose(w @ ((p - y) ** 2), target, rtol=0, atol=1e-10)
    return dict(retained=old.astype(float), candidate=candidate.astype(float))


def updates(d, n, r, base, signals, split):
    use = r < n
    y = d.win.to_numpy()[r]
    forms = dict(state=base, **{key: np.c_[base, x] for key, x in signals.items()})
    logits = {key: np.full(len(r), np.nan) for key in forms}
    for _, _, tr, te in folds(d, split == "maps"):
        a, b = np.isin(r, tr), np.isin(r, te)
        if not b.any():
            continue
        assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
        for key, x in forms.items():
            scale = StandardScaler().fit(x[a])
            fit = LogisticRegression(C=0.03, max_iter=500).fit(scale.transform(x[a]), y[a])
            assert fit.n_iter_.max() < 500 and np.isnan(logits[key][b]).all()
            logits[key][b] = fit.decision_function(scale.transform(x[b]))
    check = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
    np.testing.assert_array_equal(r[use], check["r"])
    for key, ref in [("state", "state"), ("mixed", "lag1")]:
        np.testing.assert_allclose(expit(logits[key][use]), check[ref], atol=1e-6)
    assert all(np.array_equal(np.isfinite(p), use) for p in logits.values())
    return {k: logits[k] - logits["state"] for k in signals}


def main():
    d, n, r, rd, age, state, bank = design()
    first = age == 0
    use = r < n
    start = np.full(rd.max() + 1, -1)
    start[rd[first]] = np.arange(first.sum())
    origin = start[rd[use]]
    idx = r[use]
    assert (origin >= 0).all() and len(idx) == 2308
    np.testing.assert_array_equal(rd[first][origin], rd[use])
    np.testing.assert_array_equal(age[use], d.seconds.to_numpy()[idx] - d.seconds.to_numpy()[r[first][origin]])
    assert (age[use] >= 0).all() and (age[use] <= 10).all()
    history = development()[1][r[first]]
    a, b = components(history), triads(history)
    signals = {k: a[k] for k in ("mixed", "within", "shifted", "cross", "cross_CT")}
    signals.update({k: b[k] for k in ("largest_CT", "interaction")})
    signals["joint"] = np.c_[a["mixed"], a["cross_CT"]]
    np.testing.assert_allclose(a["mixed"][origin], bank["lag1"][use], atol=1e-7)
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    regular = ~np.isin(dev["round"].to_numpy(), [1, 13])
    series = pd.factorize(dev.series)[0]
    rows = []
    for split in ("teams", "maps"):
        update = updates(d, n, r[first], state[first], signals, split)
        for ref, p in references(split, y, w).items():
            baseline = losses(p, y)
            start_metrics = metrics(w @ baseline)
            mixed = p.copy()
            mixed[idx] = expit(logit(p[idx]) + update["mixed"][origin])
            mixed_loss = (mixed - y) ** 2
            for key in ["fixed", *update]:
                q = p.copy()
                if key == "fixed":
                    q[idx] = np.clip(p[idx] + 0.1 * bank["lag1"][use], 0, 1)
                else:
                    q[idx] = expit(logit(p[idx]) + update[key][origin])
                assert np.isfinite(q).all()
                after = losses(q, y)
                stat = metrics(w @ after)
                delta = baseline[:, 0] - after[:, 0]
                advantage = interval(dev, w, mixed_loss - after[:, 0])
                nonpistol = interval(dev, w * regular / w[regular].sum(), delta)
                values = np.bincount(series, weights=w * delta)
                omit = np.argsort(values)[-2:]
                mask = ~np.isin(series, omit)
                rows.append(
                    dict(
                        split=split,
                        baseline=ref,
                        feature=key,
                        updated=len(idx),
                        ref_brier=start_metrics[0],
                        brier=stat[0],
                        **interval(dev, w, delta),
                        logloss=stat[1],
                        logloss_gain=start_metrics[1] - stat[1],
                        ece=stat[2],
                        ece_gain=start_metrics[2] - stat[2],
                        vs_mixed=advantage["gain"],
                        vs_low=advantage["lower"],
                        vs_high=advantage["upper"],
                        omit_best_two=w[mask] @ delta[mask] / w[mask].sum(),
                        nonpistol=nonpistol["gain"],
                        np_low=nonpistol["lower"],
                        np_high=nonpistol["upper"],
                    )
                )
    out = pd.DataFrame(rows)
    check = pd.read_csv(OUT / "gapyaw.csv").query("model=='lag1'")
    np.testing.assert_allclose(out.query("feature=='fixed' and baseline=='retained'").gain, check.gain, atol=1e-10)
    out.to_csv(OUT / "gaplift.csv", index=False)
    print(
        out.query("baseline=='candidate'")[
            [
                "split",
                "feature",
                "brier",
                "gain",
                "lower",
                "upper",
                "improved",
                "logloss_gain",
                "ece_gain",
                "vs_mixed",
                "omit_best_two",
                "nonpistol",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
