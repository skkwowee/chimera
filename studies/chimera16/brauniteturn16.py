"""Braunite. How often does the team that loses the first player recover?

Compare After with Direct on seven-class Brier. Measure 31-class
identity, net loss, and first loss. Equal losses require at least
one casualty on each side in the recovery statistic. Comeback means
a positive ending advantage after suffering the first loss. Fractional
first loss ties receive split credit. Price all seven outcomes in
each training fold to obtain integrated T-win odds. Use a matched
direct logistic and the same price table across all models.
Development only. Spectator prediction with no causal interpretation.
"""

import numpy as np
import pandas as pd
from braunitebridge16 import reserves
from braunitereply16 import FILE, labels, target
from smithsonitescore16 import OUT, assess, development, gather, sample, screen
from tantaliteprice16 import context, expit, groups, logistic, standard


def sides(v):
    return np.c_[v[:, :30].reshape(-1, 2, 5, 3).sum(2).reshape(-1, 6), v[:, 30]]


def result(v, quiet):
    q = sides(v)
    j = v[:, :30].reshape(-1, 10, 3)
    g = j.sum(1)
    g[:, 1] += q[:, 6]
    regain = np.c_[q[:, 1] + q[:, 2], q[:, 3] + q[:, 4]]
    ts = j[:, :5, 1:].sum(2)
    ct = j[:, 5:, :2].sum(2)
    names = np.c_[ts, ct]
    np.testing.assert_allclose(names.sum(1), regain.sum(1), atol=1.0e-6)
    return dict(
        side=q,
        person=v,
        initial=np.c_[j.sum(2), v[:, 30]],
        gain=g,
        recover=regain.sum(1),
        named=names,
        quiet=(names * quiet).sum(1),
        recoverside=regain,
        level=q[:, 1] + q[:, 4],
        reverse=q[:, 2] + q[:, 3],
    )


def price(x, y, q, cv):
    table = np.zeros((len(q), 7))
    direct = np.zeros(len(q))
    # Shared signed net advantage plus indicators for each sequence.
    design = np.c_[np.eye(7) * 2.0, np.array([-1, 0, 1, -1, 0, 1, 0]) * 4.0]
    for tr, te in zip(*cv, strict=True):
        a = standard(x, tr)
        a[:, 26:] *= 0.5
        b = logistic(np.c_[a[tr], q[tr] @ design], y[tr], penalty=125)
        table[te] = expit((a[te] @ b[:-8])[:, None] + design @ b[-8:])
        direct[te] = expit(a[te] @ logistic(a[tr], y[tr], penalty=125))
    return table, direct


def main():
    z = sample()
    idx, lag = labels(z)
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    quiet = reserves(z)[1]
    y = result(target(lag, idx), quiet)
    x = context(z, d)[0]
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        p = gather(FILE, z, s)
        pred = {k: result(v, quiet) for k, v in p.items()}
        for task, a in y.items():
            v = {k: h[task] for k, h in pred.items()}
            assess(rows, z, frame, s, task, a, v, ["after", "before"])
            if task in ("side", "recover", "reverse"):
                m = screen(z)
                assess(
                    rows,
                    dict(r=z["r"][m]),
                    frame.iloc[m],
                    s,
                    "hidden_" + task,
                    a[m],
                    {k: g[m] for k, g in v.items()},
                    ["after"],
                )
        table, prior = price(x, z["win"], y["side"], cv)
        win = {k: (table * v["side"]).sum(1) for k, v in pred.items()}
        win["current"] = prior
        assess(rows, z, frame, s, "win", z["win"], win, ["after", "before"])
        print(s, {k: round(float(((v - z["win"]) ** 2).mean()), 7) for k, v in win.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "brauniteturn.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
