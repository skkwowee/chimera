"""Does a wider fight transfer to the round winner?

For every possible first directed pair integrate over both survival bits
and the two additional team loss indicators. The 800 possible states
plus no contact are evaluated with a single conditional win regression.
Team loss indicators are capped at one each and treated as conditionally
independent. Only the training design observes future events.
"""

import cascadefit16 as cascade
import costfate16
import coststate16
import numpy as np
import pandas as pd
from cascadegrid16 import load
from commitjoint16 import data, fitlog
from costgrid16 import read
from edgevalue16 import impacts
from exactbridge16 import partners
from firstrike16 import I
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit


def terms(t, edge):
    c = t["code"]
    m = t["mass"]
    sign = np.where(I < 5, 3.0, -3.0)
    given = cascade.labels(t)[0]["extra"]
    return np.c_[
        np.einsum("ne,nef->nf", m, edge), (m * (c % 2)) @ sign, -(m * (c // 2)) @ sign, 3 * (given[:, 1] - given[:, 0])
    ]


def winner(x, effects, y, edge, a, b):
    m = fitlog(np.c_[x[a], effects[a]], y[a])
    k = x.shape[1]
    coef = m.coef_[0]
    base = x[b] @ coef[:k] + m.intercept_[0]
    common = base[:, None] + edge[b] @ coef[k:-3]
    sign = np.where(I < 5, 3.0, -3.0)
    delta = coef[-3] * (np.arange(4) % 2) - coef[-2] * (np.arange(4) // 2)
    pair = common[:, :, None] + sign[:, None] * delta
    up = coef[-1] * sign[:, None]
    return expit(base), expit(pair), expit(pair + up), expit(pair - up)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    t = read()
    z = load()
    r = t["r"]
    g, _ = data()
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    np.testing.assert_array_equal(r, z["r"])
    np.testing.assert_array_equal(r, g["r"])
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    y = d.win.to_numpy()[r]
    direct = np.c_[x, z["pool"][:, 0], z["pool"][:, 25]]
    with np.load(OUT / "edgeboard-local.npz") as f:
        edge = impacts(f, g)
    effects = terms(t, edge)
    rows = []
    designs = {k: cascade.MODES[k] for k in ["pool", "full", "wrong"]}
    base_state = coststate16.read()
    for split in ["strict", "maps", "teams", "extra"]:
        strict = split == "strict"
        use = r >= 0 if strict else (r >= n) == (split == "extra")
        folds = list(partners(d, r, n, "both", True) if strict else sets(d, n, r, split))
        pred = {k: np.zeros(len(r)) for k in [*designs, "board", "base", "direct", "pair", "edge"]}
        with np.load(OUT / f"costvalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            for key in ["base", "direct", "edge", "pair"]:
                pred[key][use] = f["full" if key == "pair" else key]
        prior = np.zeros((len(r), 51))
        with np.load(OUT / f"edgevalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r[use], f["r"])
            prior[use] = f["full"]
        if strict:
            with np.load(OUT / "cascadefit-local.npz") as f, np.load(OUT / "costfate-local.npz") as q:
                np.testing.assert_array_equal(r, f["r"])
                np.testing.assert_array_equal(r, q["r"])
                sides = {k: f[k] for k in designs}
                pair = q["full"]
        else:
            seen, bank = costfate16.fit(base_state, t, folds, dict(full=costfate16.designs()["full"]))
            np.testing.assert_array_equal(seen, use)
            pair = bank["full"]
            seen, sides = cascade.fit(z, t, folds, designs)
            np.testing.assert_array_equal(seen, use)
        for a, b in folds:
            none, same, up, down = winner(x, effects, y, edge, a, b)
            prob = prior[b, :50, None] * pair[b]
            pred["board"][b] = fitlog(direct[a], y[a]).predict_proba(direct[b])[:, 1]
            for name, side in sides.items():
                p, q = side[b, :, :, 0], side[b, :, :, 1]
                # One extra loss by the target team favors the shooter team.
                val = same + (up - same) * q * (1 - p) + (down - same) * p * (1 - q)
                pred[name][b] = prior[b, 50] * none + (prob * val).sum((1, 2))
        for p in pred.values():
            assert ((p[use] >= 0) & (p[use] <= 1)).all()
        np.savez(OUT / f"cascadevalue-{split}-local.npz", r=r[use], **{k: v[use] for k, v in pred.items()})
        contrasts = [("full", k) for k in pred if k != "full"]
        for pool, mask in [("both", use), ("core", r < n), ("extra", r >= n)] if strict else [("held", use)]:
            f = d.iloc[r[mask]]
            w = weights(f)
            for k, ref in contrasts:
                rows.append(
                    dict(
                        task="pre",
                        pool=pool,
                        split=split,
                        model=k,
                        ref=ref,
                        **compare(f, y[mask], pred[ref][mask], pred[k][mask], w),
                    )
                )
        if split in ("maps", "teams"):
            with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
                p = f["base"]
                old = f["full"]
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
            np.testing.assert_allclose(test["pair"], old, rtol=0, atol=1e-12)
            for row in report(dev, split, test, contrasts):
                rows.append(dict(task="all", pool="core", **row))
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cascadevalue.csv", index=False)
    print(df.query("pool=='both' or (task=='all' and ref=='pair')").iloc[:, :10].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
