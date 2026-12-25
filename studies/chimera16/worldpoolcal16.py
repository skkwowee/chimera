"""Nested series calibration of post-kill forecasts. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from worldbroad16 import OUT, compare, fit
from worldpoolclock16 import main as run


def main(groups=1, calls=None, margins=None, margin_prefix="worldpoolmargin16"):
    assert groups in (1, 3)
    prefix = "worldpoolcal16" if groups == 1 else "worldpoolcross16"
    if calls is not None:
        prefix = "worldpoolcalls16"
    if margins is not None:
        prefix = margin_prefix
    rows = []
    stats = []

    def nested(split, meta, g, eligible, delta, y, w, fold, context, extra, dead, target, fields, masses, predictions):
        update, z, h, clocks, second, late, left, row, role, lookup, q, broad = masses["reply_inputs"]
        n = len(g)
        ix = np.arange(n)
        series = meta.series.to_numpy()[g]
        hold = np.zeros((groups, *w.shape), bool)
        rng = np.random.default_rng(1632)
        for k, train in enumerate(w):
            ids = np.unique(series[train > 0])
            assert not np.isin(series[eligible & (fold == k)], ids).any()
            ordered = rng.permutation(ids)
            pieces = [ordered[: max(1, round(0.3 * len(ids)))]] if groups == 1 else np.array_split(ordered, groups)
            for j, chosen in enumerate(pieces):
                hold[j, k] = np.isin(series, chosen)
        if groups > 1:
            np.testing.assert_array_equal(hold.sum(0)[w > 0], 1)
        sub = (w > 0) & hold & (delta <= 96)
        assert sub.sum(2).min() > 0
        hold = hold.reshape(-1, n)
        cal = sub.any(0)
        assert not (cal & ((fold == np.arange(len(w))[:, None]) & eligible)).any()
        assert cal.sum(1).min() > 0
        # Include one original outer fit as a reproduction check.
        k0 = fold[eligible][0]
        tr = np.vstack([np.tile(w, (groups, 1)) * ~hold, w[k0]])
        sitew = np.vstack([np.tile(broad, (groups, 1)) * ~hold, broad[k0]])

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
            return np.vstack(
                [fit(mat, y * 0.998 + 0.001, ix, weights[i : i + 48], True, pen=30) for i in range(0, len(weights), 48)]
            )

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
            sel = sub[k // len(w), k % len(w)] if k < len(hold) else eligible & (fold == k0)

            def marginal(mat, changes, beta, sel=sel, mass=mass):
                width = mat.shape[1]
                logits = (mat[sel] @ beta[:width])[:, None] + changes[sel] @ beta[width:]
                return (mass[sel] * expit(logits)).sum(1)

            for key, values in zip(
                keys,
                [marginal(direct, step, b[k]), expit(direct[sel] @ a[k]), marginal(context, extra, c[k])],
                strict=True,
            ):
                if k < len(hold):
                    assert not tr[k, sel].any() and not sitew[k, sel].any()
                    inner[key][k % len(w), sel] = values
                else:
                    np.testing.assert_allclose(values, predictions[key][sel], atol=1e-6)
        if margins is not None:
            hp = masses["live_hp"].reshape(n, 2, 5)
            counts = (hp > 0).sum(2)
            assert (counts[eligible] > 0).all()
            left_count, right_count = counts.T
            net = left_count - right_count
            live = np.c_[np.ones(n), counts, net / np.sqrt(counts.sum(1).clip(1)), counts == 1]
            total_hp = hp.sum(2) / 100
            for key, features in [("count", live), ("health", np.c_[live, total_hp, total_hp / counts.clip(1)])]:
                keys.append(key)
                predictions[key] = expit((features * co(features, w)[fold]).sum(1))
                inner[key] = np.zeros_like(w)
                coef = co(features, tr)
                for j, sel in enumerate(sub.reshape(-1, n)):
                    inner[key][j % len(w), sel] = expit(features[sel] @ coef[j])
                np.testing.assert_allclose(coef[-1], co(features, w[k0 : k0 + 1])[0], atol=1e-6)
        losses = {}
        probabilities = {}
        idx = np.flatnonzero(eligible)
        weight = 1 / np.bincount(g[idx])[g[idx]]
        for key in keys:
            raw = predictions[key].clip(1e-8, 1 - 1e-8)
            assert (inner[key][cal] > 0).all()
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
                probabilities[key + tag] = pred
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
        if margins is not None:
            margins(split, meta, g, eligible, delta, y, probabilities, net)
        if calls is not None:
            calls(split, meta, g, eligible, delta, y, probabilities)
        tests = [(k + t, k + "Raw") for k in keys for t in ["Scale", "Shrink"]] + [
            ("plusHPPath" + t, k + t) for t in ["Raw", "Scale", "Shrink"] for k in keys[1:]
        ]
        compare(rows, meta, g, eligible, 16, "nested", split, losses, tests, ["winner", "logloss"])

    run(prefix=prefix, nested=nested)
    for a, suffix in [(rows, "scores"), (stats, "calibration")]:
        pd.DataFrame(a).to_csv(OUT / f"{prefix}_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, choices=(1, 3), default=1)
    main(parser.parse_args().groups)
