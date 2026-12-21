"""Integrate the named first hit when predicting the winner.

Predict the effect of each possible directed first hit on the round
forecast using the cutoff gear, HP, C4 and number alive. Only the
training design observes the hit label. Evaluate expected wins over
all 50 possible edges and the no-event option. Compare conditioning
on which side hits, direction-free edges and a direct win model.
Refit all stages under the same exclusion for each comparison.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from edgeaim16 import direction, run
from edgehazard16 import design, truth
from edgejoint16 import combine, reduce
from edgepick16 import fit, pool, read, sides
from exactbridge16 import partners
from firstrike16 import I, J
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit, softmax


def impacts(z, g):
    s = z["state"]
    n = len(g["r"])
    ct = (I >= 5).astype(float)
    sign = 1 - 2 * ct
    team = g["live"].reshape(n, 2, 5).sum(2)
    low = team[:, J // 5] <= 2
    return np.stack(
        np.broadcast_arrays(
            3 * (1 - ct),
            3 * ct,
            sign * s[:, :, 18],
            sign * s[:, :, 19],
            sign * s[:, :, 20],
            sign * s[:, :, 21],
            sign * g["carrier"][:, J],
            sign * g["carrier"][:, I],
            sign * low,
            sign * (s[:, :, 19] < 0.4),
            sign * s[:, :, 17],
        ),
        axis=2,
    )


def branches(x, y, features, t, a, b):
    effect = np.einsum("nd,ndf->nf", t["y"][a], features[a])
    model = fitlog(np.c_[x[a], effect], y[a])
    k = x.shape[1]
    bias = x[b] @ model.coef_[0, :k] + model.intercept_[0]
    return expit(np.c_[features[b] @ model.coef_[0, k:], np.zeros(b.sum())] + bias[:, None])


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    g, t0 = data()
    z, t = read()
    r = z["r"]
    np.testing.assert_array_equal(r, t0["r"])
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(np.flatnonzero(pre), r)
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    valid = sides(z["valid"])[0]
    pairs = sum(sides(t["y"]))
    hit = t["first"] <= 192
    unique = truth(t)[:, :2].max(1) == 1
    hazard = design(d, z)["side"]
    order = pool(z)
    fx = np.concatenate([order[k] for k in ["base", "velocity", "side"]], axis=2)
    action = direction(z, g)["side"]
    f = impacts(z, g)
    direct = np.c_[x, hazard]
    rows = []
    for split in ["maps", "teams", "extra", "strict"]:
        strict = split == "strict"
        use = r >= 0 if strict else (r >= n) == (split == "extra")
        pred = {k: np.zeros(len(r)) for k in ["base", "direct", "pooled", "side", "edge", "equal"]}
        if strict:
            with np.load(OUT / "edgejoint-local.npz") as cache:
                np.testing.assert_array_equal(cache["r"], r)
                full = cache["full"]
            with np.load(OUT / "edgehazard-local.npz") as cache:
                simple = cache["side"]
        else:
            full = np.zeros((len(r), 51))
            simple = np.zeros((len(r), 3))
        seen = np.zeros(len(r), bool)
        for a, b in partners(d, r, n, "both", True) if strict else sets(d, n, r, split):
            assert not seen[b].any()
            seen[b] = True
            if not strict:
                tr = a & hit
                beta = fit(fx[tr], valid[tr], pairs[tr])
                rank = softmax(np.where(valid[b], fx[b] @ beta, -np.inf), axis=1)
                p = fitlog(hazard[a], hit[a]).predict_proba(hazard[b])[:, 1]
                who = run(action, t, a, b)
                full[b] = combine(p, rank, who)
                known = a & unique
                q = fitlog(hazard[known], truth(t)[known, 0]).predict_proba(hazard[b])[:, 1]
                simple[b] = np.c_[p * q, p * (1 - q), 1 - p]
            pred["base"][b] = fitlog(x[a], y[a]).predict_proba(x[b])[:, 1]
            pred["direct"][b] = fitlog(direct[a], y[a]).predict_proba(direct[b])[:, 1]
            response = branches(x, y, f, t, a, b)
            equal = combine(
                1 - full[b, 50],
                sum(sides(full[b, :50])) / (1 - full[b, 50, None]).clip(min=1e-14),
                np.full((b.sum(), 25), 0.5),
            )
            pred["edge"][b] = (full[b] * response).sum(1)
            pred["equal"][b] = (equal * response).sum(1)
            coarse = branches(x, y, f[:, :, :2], t, a, b)[:, [0, 25, 50]]
            pred["side"][b] = (reduce(full[b], "side") * coarse).sum(1)
            pred["pooled"][b] = (simple[b] * coarse).sum(1)
        np.testing.assert_array_equal(seen, use)
        np.testing.assert_allclose(full[use].sum(1), 1)
        np.savez(OUT / f"edgevalue-{split}-local.npz", r=r[use], full=full[use], **{k: v[use] for k, v in pred.items()})
        contrasts = (
            [(k, "base") for k in pred if k != "base"]
            + [("edge", k) for k in ("direct", "pooled", "side", "equal")]
            + [("side", "pooled")]
        )
        for poolname, mask in (
            [("both", use), ("core", use & (r < n)), ("extra", use & (r >= n))] if strict else [("held", use)]
        ):
            frame = d.iloc[r[mask]]
            w = weights(frame)
            for k, ref in contrasts:
                rows.append(
                    dict(
                        task="pre",
                        pool=poolname,
                        split=split,
                        model=k,
                        ref=ref,
                        **compare(frame, y[mask], pred[ref][mask], pred[k][mask], w),
                    )
                )
        if split in ("teams", "maps"):
            with np.load(OUT / f"leanforce-{split}-local.npz") as z0:
                p = z0["base"].copy()
                m = (p > 0) & (p < 1)
                p[m] = expit(0.5 * (logit(z0["count"][m]) + logit(z0["skilled"][m])))
            chk = weights(dev) @ ((p - dev.win.to_numpy()) ** 2)
            np.testing.assert_allclose(
                chk, {"maps": 0.1486256880772483, "teams": 0.14704053015730417}[split], atol=1e-10, rtol=0
            )
            test = dict(base=p)
            allow = use.copy()
            allow[use] = m[r[use]]
            for k in pred:
                if k == "base":
                    continue
                q = p.copy()
                delta = logit(pred[k][allow]) - logit(pred["base"][allow])
                q[r[allow]] = expit(logit(q[r[allow]]) + 0.5 * delta)
                test[k] = q
            np.savez(OUT / f"edgevalue-{split}-benchmark-local.npz", **test)
            for row in report(dev, split, test, contrasts):
                rows.append(dict(task="all", pool="core", **row))
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "edgevalue.csv", index=False)


if __name__ == "__main__":
    main()
