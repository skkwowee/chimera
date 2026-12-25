"""Nested series calibration of post-kill forecasts. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from worldbroad16 import OUT, compare, fit
from worldpoolclock16 import main as run


def main():
    rows = []
    stats = []

    def nested(split, meta, g, eligible, delta, y, w, fold, context, extra, dead, target, fields, masses, predictions):
        update, z, h, clocks, second, late, left, row, role, lookup, q, broad = masses["reply_inputs"]
        n = len(g)
        ix = np.arange(n)
        series = meta.series.to_numpy()[g]
        hold = np.zeros_like(w, bool)
        rng = np.random.default_rng(1632)
        for k, train in enumerate(w):
            ids = np.unique(series[train > 0])
            assert not np.isin(series[eligible & (fold == k)], ids).any()
            chosen = rng.permutation(ids)[: max(1, round(0.3 * len(ids)))]
            hold[k] = np.isin(series, chosen)
        cal = (w > 0) & hold & (delta <= 96)
        assert not (cal & ((fold == np.arange(len(w))[:, None]) & eligible)).any()
        assert cal.sum(1).min() > 0
        # Include one original outer fit as a reproduction check.
        k0 = fold[eligible][0]
        tr = np.vstack([w * ~hold, w[k0]])
        sitew = np.vstack([broad * ~hold, broad[k0]])

        def total(x):
            return np.bincount(row, x, minlength=n)

        obs = np.flatnonzero(second)

        def reply(add):
            x = np.c_[update, add]
            co = np.vstack([fit(x, second, h, tr[k : k + 5, clocks], True, pen=32) for k in range(0, len(tr), 5)])
            rate = np.exp(co @ x.T)
            prob = rate / (1 + np.stack([total(a) for a in rate])[:, row])
            feat = np.c_[np.ones(len(row)), left, role, update[:, -16:], add]
            beta = fit(feat[obs], late[obs], np.arange(len(obs)), (tr * (delta <= 96))[:, row[obs]], True, pen=32)
            delayed = prob * expit(beta @ feat.T)
            return prob - delayed, delayed

        _, fixed = reply(np.empty((len(row), 0)))
        fast, slow = reply(z)
        post = extra[ix, 1 + dead]
        step = extra - post[:, None]
        direct = np.c_[context, post, fields]

        def co(mat, weights):
            return fit(mat, y * 0.998 + 0.001, ix, weights, True, pen=30)

        a = co(direct, tr)
        b = co(np.c_[direct, step[ix, target]], tr)
        c = co(np.c_[context, extra[ix, target]], sitew)
        keys = ["plusHPPath", "plusHPDirect", "site"]
        inner = {key: np.zeros_like(w) for key in keys}
        for k in range(len(tr)):
            prob = fixed[k] + fast[k] * (1 - total(fixed[k])[row]) / (1 - total(slow[k])[row]).clip(1e-12)
            mass = np.zeros(extra.shape[:2])
            mass[ix, 1 + dead] = 1 - total(prob)
            np.add.at(mass, (row, lookup[dead[row], q]), prob)
            np.testing.assert_allclose(mass.sum(1), 1)
            sel = cal[k] if k < len(w) else eligible & (fold == k0)

            def marginal(mat, changes, beta, sel=sel, mass=mass):
                width = mat.shape[1]
                logits = (mat[sel] @ beta[:width])[:, None] + changes[sel] @ beta[width:]
                return (mass[sel] * expit(logits)).sum(1)

            for key, values in zip(
                keys,
                [marginal(direct, step, b[k]), expit(direct[sel] @ a[k]), marginal(context, extra, c[k])],
                strict=True,
            ):
                if k < len(w):
                    inner[key][k, sel] = values
                else:
                    np.testing.assert_allclose(values, predictions[key][sel], atol=1e-6)
        losses = {}
        idx = np.flatnonzero(eligible)
        weight = 1 / np.bincount(g[idx])[g[idx]]
        for key in keys:
            raw = predictions[key].clip(1e-8, 1 - 1e-8)
            logits = logit(inner[key].clip(1e-8, 1 - 1e-8))
            for tag, pen in [("Raw", None), ("Scale", 0), ("Shrink", 50)]:
                scale = np.ones(len(w))
                if pen is not None:
                    ww = cal * w
                    for _ in range(15):
                        p = expit(scale[:, None] * logits)
                        grad = (ww * (p - y) * logits).sum(1) + pen * (scale - 1)
                        hess = (ww * p * (1 - p) * logits**2).sum(1) + pen
                        scale = np.clip(scale - grad / hess.clip(0.001), 0.5, 2.0)
                pred = expit(scale[fold] * logit(raw))
                losses[key + tag] = np.c_[(pred - y) ** 2, -y * np.log(pred) - (1 - y) * np.log1p(-pred)]
                err = pred[idx] - y[idx]
                ece = np.abs(np.bincount((pred[idx] * 10).astype(int), weight * err)).sum() / weight.sum()
                stats.append(
                    dict(
                        split=split,
                        model=key,
                        method=tag,
                        scale=np.average(scale[fold[idx]], weights=weight),
                        min_scale=scale.min(),
                        max_scale=scale.max(),
                        bias=np.average(err, weights=weight),
                        ece=ece,
                    )
                )
        tests = [(k + t, k + "Raw") for k in keys for t in ["Scale", "Shrink"]] + [
            ("plusHPPath" + t, k + t) for t in ["Raw", "Scale", "Shrink"] for k in keys[1:]
        ]
        compare(rows, meta, g, eligible, 16, "nested", split, losses, tests, ["winner", "logloss"])

    run(prefix="worldpoolcal16", nested=nested)
    for a, suffix in [(rows, "scores"), (stats, "calibration")]:
        pd.DataFrame(a).to_csv(OUT / f"worldpoolcal16_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
