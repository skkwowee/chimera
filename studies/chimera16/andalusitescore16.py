"""Andalusite. Score the early exchange by player and signed swing.

Keep all pauses for the probability scores. Pick accuracy alone
conditions on a trade. Positive swing means that the wounded team
improves its player differential. Fixed-prediction series intervals
are descriptive over overlapping development windows. Audit how often
the predicted return exceeds the corresponding killer-death estimate
from the separate casualty head. These heads need not be coherent.
"""

import numpy as np
import pandas as pd
from andalusitenet16 import MAIN, SPLITS, TEST, load, path
from anorthitecalls16 import pairprob
from scapolitescore16 import OUT, bootstrap, complete, counts, development, joint, labels, marginal, outcomes
from vesuvianitenet16 import path as prior
from vesuvianitenet16 import read


def get(z, s, k):
    if k == "late":
        i = z["age"] == 32
        p = read({c: z[c][i] for c in ("r", "tick", "v")}, prior(s, "fresh"))
        n = p.shape[1]
        r = pairprob(p[:, :, :412])
        t = p[:, :, 422:].mean(0).reshape(n, 10, 5, 5)
        return dict(prior=p[:, :, :111], triple=t, loss=r["loss"])
    with np.load(path(s, k)) as f:
        for c in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[c], f[c])
        return {c: f[c].astype(float) for c in ("prior", "pair", "triple", "loss", "safe", "direct")}


def project(z, q):
    a = np.arange(10)[None, :] // 5 == z["side"][:, None]
    live = z["ten_live"]
    diff = (a & live).sum(1) - (~a & live).sum(1)
    u, v = np.indices((6, 6)).reshape(2, 36)
    change = np.sign(u - v - diff[:, None])
    up = (q * (change > 0)).sum(1)
    down = (q * (change < 0)).sum(1)
    return np.c_[down, 1 - up - down, up]


def gold(z):
    y = labels(z)
    t = outcomes(z)
    trader = marginal(t)
    dead = z["ten_y"][:, :, 2].astype(float)
    state = counts(z["ten_live"], dead, z["side"])
    return dict(
        first=y["first"],
        event=y["event"],
        trader=trader,
        triple=complete(t),
        any=1 - trader[:, 10],
        live_return=complete(trader[:, :10] * (1 - dead)),
        counts=state,
        swing=project(z, state),
        death=dead,
        loss=y["loss"],
        direct=z["win"],
    )


def evaluate(z, o):
    p = o["prior"]
    t = o["triple"]
    q, d, _ = joint(z, p)
    trader = marginal(t)
    a = 1 - trader[:, 10]
    est = dict(
        first=p[:, :, :11].mean(0),
        counts=q,
        death=d,
        swing=project(z, q),
        trader=trader,
        triple=complete(t),
        any=a,
        loss=o["loss"].sum((1, 2)),
    )
    if "pair" in o:
        est.update(
            event=np.c_[o["pair"].reshape(len(q), 60), p[:, :, 10].mean(0)],
            live_return=complete(o["safe"]),
            direct=o["direct"],
        )
    return est


def main():
    z = load()
    d = development()[0]
    y = gold(z)
    active = y["any"] > 0
    scope = {}
    for a in (0, 16, 32):
        ok = z["age"] == a
        for sub in (False, True):
            m = ok & active if sub else ok
            scope[a, sub] = m, bootstrap(d, z["r"][m])
    rows = []
    for s in SPLITS:
        for k in MAIN + ("late",) + (TEST if s == "strict" else ()):
            b = get(z, s, k)
            late = k == "late"
            m = z["age"] == 32 if late else np.ones(len(active), bool)
            sel = {c: z[c][m] for c in ("ten_live", "ten_y", "side")}
            u = evaluate(sel, b)
            err = {}
            for c, p in u.items():
                e = (p - y[c][m]) ** 2
                if e.ndim == 2:
                    e = e.sum(1)
                if c == "death":
                    e = e / sel["ten_live"].sum(1)
                err[c] = e
            err["accuracy"] = (u["trader"][:, :10].argmax(1) == y["trader"][m].argmax(1)).astype(float)
            if k == "fresh":
                ref = err
                for age in (0, 16, 32):
                    mask = z["age"] == age
                    excess = (b["triple"][mask].sum(3) - b["loss"][mask]).clip(0).sum((1, 2))
                    print(s, age, "excess", round(excess.mean(), 6), round(excess.max(), 6), flush=True)
                continue
            for a in (32,) if late else (0, 16, 32):
                for c, e in err.items():
                    sub = c == "accuracy"
                    sel, interval = scope[a, sub]
                    goal = ref[c][sel]
                    base = e[sel[m]]
                    rows.append(
                        dict(
                            split=s,
                            age=a,
                            ref=k,
                            task=c,
                            n=len(base),
                            base=base.mean(),
                            score=goal.mean(),
                            **interval(goal - base if sub else base - goal),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "andalusitescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and ref=='here' and task=='trader'").to_string(index=False))


if __name__ == "__main__":
    main()
