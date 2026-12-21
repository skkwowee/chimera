"""Predict the first opposing gun kill within five seconds at all preplant clocks.

Fit separate hazards for a death, the pair given a death and the
direction given the pair. Pair ranking shares parameters across 25
identities and both directions. Estimate which member will be killed
using pairwise feature differences. Keep ambiguous first directions
out of that final regression and share the tie when scoring.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from costhurt16 import family
from edgeaim16 import direction
from edgehazard16 import design
from edgejoint16 import combine, reduce
from edgepick16 import fit, pool, sides
from edgepick16 import read as board
from exactbridge16 import partners
from firstrike16 import I, J
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from scipy.special import expit, softmax
from volleygrid16 import read


def folds(d, r, n, split):
    if split == "strict":
        return r >= 0, list(partners(d, r, n, "both", True))
    return (r >= n) == (split == "extra"), list(sets(d, n, r, split))


def features(z, g):
    views = direction(z, g)
    n = len(g["r"])
    ix = np.arange(n)[:, None]
    with np.load(OUT / "costhurt-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        gun = family(f["held"])
        armor = f["armor"] > 0
        helmet = f["helmet"]
    use = I[:25]
    other = J[:25]
    # Compare equipment and whether ready teammates can assist either member.
    with np.load(OUT / "coststate-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        cover = f["support"][:, :25]
        wrong = f["wrong"][:, :25]

    def equip(p):
        a, b = p[:, use], p[:, other]

        def describe(u):
            return np.stack([*(gun[ix, u] == k for k in range(1, 9)), armor[ix, u], helmet[ix, u]], axis=2).astype("f")

        return describe(a) - describe(b)

    gear = equip(np.broadcast_to(np.arange(10), (n, 10)))

    def add(gear, proj):
        delta = proj[:, :, :6] - proj[:, :, 6:]
        return np.concatenate([views["side"], gear, delta], axis=2)

    return dict(full=add(gear, cover), peer=add(equip(g["peer"]), wrong), plain=views["side"], base=views["base"])


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    z, _ = board()
    np.testing.assert_array_equal(r, z["r"])
    g, _ = data()
    np.testing.assert_array_equal(r, g["r"])
    pair = pool(z)
    x = np.concatenate([pair[k] for k in ["base", "velocity", "side"]], axis=2)
    valid = sides(z["valid"])[0]
    hazard = design(d, z)["side"]
    action = features(z, g)
    hit = t["k"] >= 0
    known = hit & ~t["alt"]
    p, q = sides(t["edge"])
    y = p + q
    j = y.argmax(1)
    outcome = p.sum(1) > 0
    truth = np.c_[t["edge"], ~hit]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        first = np.zeros(len(r))
        rank = np.zeros((len(r), 25))
        pred = {k: np.zeros_like(rank) for k in action}
        seen = np.zeros(len(r), bool)
        for step, (a, b) in enumerate(groups):
            assert not seen[b].any() and not (a & b).any()
            seen[b] = True
            first[b] = fitlog(hazard[a], hit[a]).predict_proba(hazard[b])[:, 1]
            tr = a & hit
            beta = fit(x[tr], valid[tr], y[tr])
            rank[b] = softmax(np.where(valid[b], x[b] @ beta, -np.inf), axis=1)
            tr = a & known
            for key, mat in action.items():
                m = fitlog(mat[tr, j[tr]].astype(float), outcome[tr], 0.15)
                pred[key][b] = expit(mat[b] @ m.coef_[0] + m.intercept_[0])
            if step % 20 == 0:
                print(split, step, flush=True)
        np.testing.assert_array_equal(seen, use)
        pred["flat"] = np.full_like(rank, 0.5)
        bank = {k: combine(first[use], rank[use], u[use]) for k, u in pred.items()}
        np.savez(OUT / f"volleyfirst-{split}-local.npz", r=r[use], **bank)
        assert not bank["full"][:, :50][~z["valid"][use]].any()
        for task in ["edge", "victim", "shooter", "side", "direction"]:
            mask = known[use] if task == "direction" else use[use]
            f = d.iloc[r[use][mask]]
            w = np.ones(len(f)) / len(f)
            losses = {}
            for k, v in bank.items():
                if task == "direction":
                    fitrows = known & use
                    losses[k] = (pred[k][fitrows, j[fitrows]] - outcome[fitrows]) ** 2
                else:
                    losses[k] = ((reduce(v, task) - reduce(truth[use], task)) ** 2).sum(1)
            for ref in ["peer", "plain", "base", "flat"]:
                old, new = losses[ref], losses["full"]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=len(f),
                        base=w @ old,
                        brier=w @ new,
                        gain=w @ (old - new),
                        **compare(f, old - new, w),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "volleyfirst.csv", index=False)
    print(pd.DataFrame(rows).query("split=='strict' and ref=='plain'").iloc[:, :7].to_string(index=False))


if __name__ == "__main__":
    main()
