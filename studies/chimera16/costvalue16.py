"""Does forecasting survival after the first hit improve round odds?

The four states are both survive, victim dies, shooter dies and both
die. For each potential first damaging pair use its own members' HP,
gear and C4 status in the winner fit and account for which side loses
a player. Integrate over all 200 states plus no hit before evaluating.
No outcome at the held cutoff enters a forecast. All conditioning fits
use the same outer exclusions as the first-hit probabilities.

Two winner fits test the additional information in named casualties.
The smaller fit knows which side suffers the death. The larger also
uses which player's gear, HP or C4 was lost. Ties supply a fractional
design at training, as in edgevalue16. Score their full mixture at test.
"""

import costgrid16
import coststate16
import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from costfate16 import designs, fit
from edgevalue16 import impacts
from exactbridge16 import partners
from firstrike16 import I, J
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit


def adjustment(g):
    # Benefits from losing an opponent and costs of losing an ally.
    n = len(g["r"])

    def player(k):
        side = np.where(k < 5, -1.0, 1.0)
        return np.stack(
            np.broadcast_arrays(
                3 * side, side * g["health"][:, k], side * g["gear"][:, k], side * g["carrier"][:, k], np.ones((n, 50))
            ),
            axis=2,
        )

    return player(J), player(I)


def conditional(x, y, t, edge, adj, a, b, named):
    width = 5 if named else 1
    target, actor = (v[:, :, :width] for v in adj)
    mass = t["mass"][a]
    code = t["code"][a]
    terms = [np.einsum("ne,nek->nk", mass * v, z[a]) for v, z in [(code % 2, target), (code // 2, actor)]]
    training = np.c_[x[a], np.einsum("ne,nek->nk", mass, edge[a]), *terms]
    model = fitlog(training, y[a])
    coef = model.coef_[0]
    k = x.shape[1]
    base = x[b] @ coef[:k] + model.intercept_[0]
    common = base[:, None] + edge[b] @ coef[k : k + edge.shape[2]]
    actor_delta = actor[b] @ coef[-width:]
    target_delta = target[b] @ coef[-2 * width : -width]
    p = expit(
        np.stack([common, common + target_delta, common + actor_delta, common + target_delta + actor_delta], axis=2)
    )
    return p, expit(base)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    t = costgrid16.read()
    z = coststate16.read()
    r = t["r"]
    g, _ = data()
    np.testing.assert_array_equal(g["r"], r)
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(np.flatnonzero(pre), r)
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    with np.load(OUT / "edgeboard-local.npz") as f:
        edge = impacts(f, g)
    adj = adjustment(g)
    rows = []
    keys = ("state", "gear", "team", "full", "wrong")
    for split in ["strict", "maps", "teams", "extra"]:
        strict = split == "strict"
        use = r >= 0 if strict else (r >= n) == (split == "extra")
        folds = list(partners(d, r, n, "both", True) if strict else sets(d, n, r, split))
        if strict:
            with np.load(OUT / "costfate-local.npz") as f:
                np.testing.assert_array_equal(r, f["r"])
                bank = {k: f[k] for k in keys}
        else:
            seen, bank = fit(z, t, folds, {k: designs()[k] for k in keys})
            np.testing.assert_array_equal(seen, use)
        pred = {k: np.zeros(len(r)) for k in [*keys, "named", "base", "edge", "direct", "side"]}
        with np.load(OUT / f"edgevalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            prior = np.zeros((len(r), 51))
            prior[use] = f["full"]
            for k in ("base", "edge", "direct", "side"):
                pred[k][use] = f[k]
        for a, b in folds:
            assert not np.any(a & b)
            simple, none = conditional(x, y, t, edge, adj, a, b, False)
            for k, p in bank.items():
                pred[k][b] = (prior[b, :50] * (simple * p[b]).sum(2)).sum(1) + prior[b, 50] * none
            specific, empty = conditional(x, y, t, edge, adj, a, b, True)
            pred["named"][b] = (prior[b, :50] * (specific * bank["full"][b]).sum(2)).sum(1) + prior[b, 50] * empty
        np.savez(OUT / f"costvalue-{split}-local.npz", r=r[use], **{k: v[use] for k, v in pred.items()})
        contrasts = [("full", k) for k in ("base", "direct", "edge", "side", "state", "gear", "team", "wrong")] + [
            ("named", k) for k in ("base", "edge", "full")
        ]
        for pool, m in [("both", use), ("core", r < n), ("extra", r >= n)] if strict else [("held", use)]:
            f = d.iloc[r[m]]
            w = weights(f)
            for k, ref in contrasts:
                rows.append(
                    dict(
                        task="pre",
                        pool=pool,
                        split=split,
                        model=k,
                        ref=ref,
                        **compare(f, y[m], pred[ref][m], pred[k][m], w),
                    )
                )
        if split in ("teams", "maps"):
            with np.load(OUT / f"edgevalue-{split}-benchmark-local.npz") as f:
                p = f["base"]
                old = f["edge"]
            test = dict(base=p)
            valid = use.copy()
            valid[use] = (p[r[use]] > 0) & (p[r[use]] < 1)
            for k in pred:
                if k == "base":
                    continue
                q = p.copy()
                shift = logit(pred[k][valid]) - logit(pred["base"][valid])
                q[r[valid]] = expit(logit(p[r[valid]]) + 0.5 * shift)
                test[k] = q
            np.testing.assert_allclose(test["edge"], old, rtol=0, atol=1e-12)
            np.savez(OUT / f"costvalue-{split}-benchmark-local.npz", **test)
            for row in report(dev, split, test, contrasts):
                rows.append(dict(task="all", pool="core", **row))
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "costvalue.csv", index=False)


if __name__ == "__main__":
    main()
