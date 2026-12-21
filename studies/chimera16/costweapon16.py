"""Does forecasting instant death improve sustained exchange prediction?

Condition on the pair giving first firearm damage in training. Fit the
immediate death of the recipient and then both remaining survival
processes. The recipient cannot survive an immediate death. At test
integrate that branch before using the probabilities of first links.
Compare a direct two-second model using the exact same cutoff loadouts
and an assignment control rotating the weapon and armor details only.
"""

import costgrid16
import coststate16
import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from costfate16 import designs, project, samples, train
from costhurt16 import family
from costjoint16 import benefit, targets
from costvalue16 import adjustment, conditional
from edgevalue16 import impacts
from exactbridge16 import partners
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from leanforce16 import models
from order16 import weights
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def forecast(x, y, w, test):
    m = LogisticRegression(C=0.12, solver="newton-cholesky", max_iter=60, tol=2e-6).fit(x, y, sample_weight=w)
    assert m.n_iter_.max() < 60
    return expit(test @ m.coef_[0] + m.intercept_[0])


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, _ = data()
    z = coststate16.read()
    t = costgrid16.read()
    r = t["r"]
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        held = family(f["held"])
        helmet = f["helmet"]
        armor = f["armor"] > 0
    with np.load(OUT / "edgeboard-local.npz") as f:
        edge = impacts(f, g)
    adj = adjustment(g)
    _, state, book, _ = models(d, h)
    base = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    with np.load(OUT / "edgevalue-strict-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prior = f["full"]
    with np.load(OUT / "costfate-local.npz") as f:
        reference = f["full"]

    def item(peer):
        row = np.arange(len(r))[:, None]
        a, b = (g["peer"][:, k] if peer else k for k in (I, J))
        shooter = held[row, a]
        victim = held[row, b]
        return np.stack(
            [
                *(2 * (shooter == k) for k in range(1, 9)),
                helmet[row, b],
                armor[row, b],
                helmet[row, a],
                armor[row, a],
                victim == 1,
                victim >= 6,
                (shooter == 4) & ~helmet[row, b],
                (shooter >= 6) & ~armor[row, b],
            ],
            axis=2,
        ).astype("f")

    z["weapon"] = item(False)
    z["rotated"] = item(True)
    i, j, parts, code, w = samples(z, t)
    instant = t["immediate"][i, j] % 2 == 1
    assert not (instant & (code % 2 == 0)).any()
    shared = designs()["full"]
    raw = np.column_stack([parts[k] for k in shared])
    pred = {k: np.zeros_like(reference) for k in ("weapon", "rotated", "chain")}
    pred["baseline"] = reference
    wins = {k: np.zeros(len(r)) for k in pred}
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        use = a[i]
        x = np.concatenate([z[k][b] for k in shared], axis=2)
        for key in ["rotated", "weapon"]:
            features = np.c_[raw[use], parts[key][use]]
            test = np.concatenate([x, z[key][b]], axis=2)
            pred[key][b] = project(train(features, code[use], w[use]), test)
        fire = instant[use]
        p = forecast(features, fire, w[use], test)
        reply = forecast(features[fire], code[use][fire] // 2, w[use][fire], test)
        keep = project(train(features[~fire], code[use][~fire], w[use][~fire]), test)
        both = (1 - p[:, :, None]) * keep
        both[:, :, 1] += p * (1 - reply)
        both[:, :, 3] += p * reply
        pred["chain"][b] = both
        response, none = conditional(base, y, t, edge, adj, a, b, False)
        for k, q in pred.items():
            wins[k][b] = (prior[b, :50] * (response * q[b]).sum(2)).sum(1) + prior[b, 50] * none
        if it % 25 == 0:
            print(it, flush=True)
    with np.load(OUT / "costvalue-strict-local.npz") as f:
        np.testing.assert_allclose(wins["baseline"], f["full"], atol=1e-10, rtol=0)
    truth = benefit(targets(t))
    truth2 = np.eye(4)[code]
    for p in pred.values():
        np.testing.assert_allclose(p.sum(2), 1, atol=2e-7)
    np.savez(OUT / "costweapon-local.npz", r=r, **{k: pred[k] for k in ("weapon", "chain")})
    rows = []
    for scope, mask in dict(all=r >= 0, core=r < n, extra=r >= n).items():
        for task in ["given", "swing", "win"]:
            m = mask[i] if task == "given" else mask
            f = d.iloc[r[i[m]] if task == "given" else r[m]]
            weight = (
                w[m] / w[m].sum() if task == "given" else weights(f) if task == "win" else np.ones(m.sum()) / m.sum()
            )
            loss = {}
            for key, p in pred.items():
                if task == "given":
                    v = ((p[i[m], j[m]] - truth2[m]) ** 2).sum(1)
                elif task == "swing":
                    v = ((benefit(p[m] * prior[m, :50, None]) - truth[m]) ** 2).sum(1)
                else:
                    v = (y[m] - wins[key][m]) ** 2
                loss[key] = v
            for k, ref in [("weapon", "baseline"), ("weapon", "rotated"), ("chain", "weapon"), ("chain", "baseline")]:
                diff = loss[ref] - loss[k]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=k,
                        ref=ref,
                        n=len(f),
                        brier=weight @ loss[k],
                        gain=weight @ diff,
                        **compare(f, diff, weight),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "costweapon.csv", index=False)


if __name__ == "__main__":
    main()
