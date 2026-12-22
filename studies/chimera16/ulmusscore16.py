"""Ulmus. Score all eligible development injuries at the +16 pause.

Fixed primary is MSE of net casualties from the eleven-way graph head
versus the training-fold projection. Actor sums, conditional win updates,
individual role scores and de-duplicated sensitivity checks are secondary.
Independent combines the ten role death risks with a Poisson-binomial
calculation. This independence approximation is only a diagnostic.
Update applies the approximate Tupelo score slope of .9, fixed before
evaluating win changes, to the actor mean minus the linear projection.
Per-player and edge losses are averaged inside active episodes first.
Clean removes overlapping rosters and includes only unresolved episodes.
"""

import sys

import numpy as np
import pandas as pd
import ulmusclean16 as clean
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from scipy.special import expit
from ulmusnet16 import BANK, EARLY, FILE, MAIN, REV, SPLITS, TEST, K, V, path, targets
from ulmusprior16 import PRIOR, STATES


def read(t, s, key):
    with np.load(clean.path(key) if s == "clean" else path(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        return f["pred"].astype(float)


def distribution(p):
    # Count opponents who die and wounded-side players who survive.
    # Subtract five, including five dormant Bernoulli slots for the injured side.
    prob = p.copy()
    prob[:, :5] = 1 - prob[:, :5]
    out = np.ones((len(p), 1))
    for q in prob.T:
        out = np.pad(out * (1 - q[:, None]), ((0, 0), (0, 1))) + np.pad(out * q[:, None], ((0, 0), (1, 0)))
    np.testing.assert_allclose(out.sum(1), 1.0, atol=2.0e-6)
    return out


def laws(t, p):
    live = t["alive"][:, :, 2]
    row = np.arange(len(p))
    actor = p[:, 16:116].reshape(-1, 10, 10)
    pair = p[:, 116:].reshape(-1, 50, 2)
    trade = live[row, t["threat"]] & ((t["taken"] > 16) | t["lost"])
    death = actor[:, :, :6].sum(2)
    gun = actor[:, :, :5].reshape(len(p), 50)
    return dict(
        net=p[:, :11],
        direct=p[:, 11],
        integrated=p[:, 12],
        trade=p[:, 13] * trade,
        base=p[:, 14],
        linear=p[:, 15],
        killer=actor[:, :, :7],
        onset=actor[:, :, 7:],
        death=death,
        source=gun,
        damage=pair.sum(2),
        early=pair[:, :, 0],
        independent=distribution(death),
    )


def resolve(s, t):
    from aldernet16 import folds

    if s == "clean":
        with np.load(clean.CLEAN) as f:
            te = f["te"]
            price = f["prior"]
    else:
        te = folds(development()[0], t["r"], s)[1]
        with np.load(PRIOR) as f:
            price = f[s]
    return expit(price[te][np.argsort(np.where(te)[1]), 2:].astype(float))


def score(t, u, h, q, price):
    live = t["alive"][:, :, 2]
    ok = live[:, V] & live[:, K]
    died = u["killer"] < 6
    z = died[:, 5:].sum(1) - died[:, :5].sum(1)
    y = t["won"]
    actor = targets(t, h)

    def summed(p, ids):
        return ((np.eye(p.shape[-1])[ids] - p) ** 2).sum(-1)

    def avg(x, mask=live):
        return (x * mask).sum(1) / mask.sum(1).clip(1)

    def sq(v):
        return (v - y) ** 2

    shift = q["independent"] @ STATES - q["linear"]
    base = q["base"]
    update = 0.9 * base * (1 - base) * shift
    value = (q["independent"] * price).sum(1)
    value[~live.any(1)] = base[~live.any(1)]
    return dict(
        net=(q["net"] @ STATES - z) ** 2,
        linear=(q["linear"] - z) ** 2,
        players=(q["independent"] @ STATES - z) ** 2,
        bins=summed(q["net"], z + 5),
        independent=summed(q["independent"], z + 5),
        death=avg((q["death"] - died) ** 2),
        killer=avg(summed(q["killer"], u["killer"])),
        onset=avg(summed(q["onset"], actor[..., 0])),
        damage=avg((q["damage"] - (u["duel"][:, REV] <= 128)) ** 2, ok),
        early=avg((q["early"] - (u["duel"][:, REV] <= 48)) ** 2, ok),
        trade=(q["trade"] - ((t["outcome"] == 3) & (t["dead"] > 16))) ** 2,
        direct=sq(q["direct"]),
        integrated=sq(q["integrated"]),
        base=sq(base),
        value=sq(value),
        update=sq((base + update).clip(0, 1)),
        half=sq((base + 0.5 * update).clip(0, 1)),
    )


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    d = development()[0]
    r = t["r"]
    ready = t["alive"][:, :, 2].any(1)
    all_rows = np.arange(len(r))
    firsts = first(r, t["clock"], -all_rows)
    rows = []
    for s in SPLITS + (() if "--base" in sys.argv else ("clean",)):
        price = resolve(s, t)
        keys = clean.MODELS if s == "clean" else MAIN + (TEST if s == "strict" else ())
        losses = {k: score(t, u, h, laws(t, read(t, s, k)), price) for k in keys}
        for scope, ids in dict(all=all_rows, first=firsts).items():
            if s == "clean":
                ids = ids[ready[ids]]
            open0 = ids[ready[ids]]
            boot = {k: bootstrap(d, r[i]) for k, i in ((False, ids), (True, open0))}

            def record(task, k, a, ref, b, ids=ids, open0=open0, scope=scope, s=s, boot=boot):
                active = task in ("death", "damage", "killer", "onset", "early")
                ix = open0 if active else ids
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        target=task,
                        model=k,
                        ref=ref,
                        n=len(ix),
                        score=a[ix].mean(),
                        base=b[ix].mean(),
                        **boot[active]((b - a)[ix]),
                    )
                )

            g = losses["graph"]
            for k, v in losses.items():
                if k == "graph":
                    continue
                if scope == "first" and k not in ("count", "still"):
                    continue
                for task in g:
                    if task in ("base", "linear"):
                        continue
                    if k == "count" and task not in ("net", "bins", "integrated", "direct", "trade"):
                        continue
                    record(task, "graph", g[task], k, v[task])
            for k in ("net", "players"):
                record("balance", k, g[k], "linear", g["linear"])
            record("balance", "players", g["players"], "net", g["net"])
            record("balance", "count", losses["count"]["net"], "linear", g["linear"])
            record("distribution", "independent", g["independent"], "net", g["bins"])
            for k in ("integrated", "direct", "value", "update", "half"):
                record("win", k, g[k], "context", g["base"])
        print(s, [(k, round(v.mean(), 6)) for k, v in losses["graph"].items()], flush=True)
    if "--base" not in sys.argv:
        pd.DataFrame(rows).to_csv(OUT / "ulmusscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
