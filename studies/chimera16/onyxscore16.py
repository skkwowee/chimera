"""Onyx. Helper Brier and paired series intervals for same-case updates.

A view sample between +40 and +64 followed by a first discharge
after +64 is ordered. Through also requires a late hit on the
original shooter. Win is from a separate, shared-body head.
"""

import numpy as np
import pandas as pd
from history16 import development
from onyxgear16 import MAIN, OUT, SPLITS, TEST, labels, load, path
from rotateroute16 import bootstrap


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "j"):
            np.testing.assert_array_equal(z[col], f[col])
        return f["pred"].astype(float)


def truth(z):
    a, b, c, v = labels(z).T
    return np.c_[np.eye(84)[(a * 4 + b) * 7 + c], v]


def tasks(p):
    q = p[:, :84].reshape(-1, 3, 4, 7)
    a = q.sum((2, 3))
    b = q.sum((1, 3))
    c = q.sum((1, 2))
    d = q[:, 1:, 2:]
    return dict(
        joint=p[:, :84],
        screen=a,
        view=a[:, 1:].sum(1),
        center=a[:, 2],
        fire=b[:, 1:].sum(1),
        early=b[:, 1],
        timing=b,
        sequence=d.sum((1, 2, 3)),
        through=d[:, :, :, 4:].sum((1, 2, 3)),
        impact=c,
        hit=c[:, 1:].sum(1),
        late=c[:, 4:].sum(1),
        clean=c[:, [2, 3, 5, 6]].sum(1),
        trade=c[:, [3, 6]].sum(1),
        win=p[:, 84],
    )


def loss(y, q):
    err = (y - q) ** 2
    return err if err.ndim == 1 else err.sum(1)


def main():
    z = load()
    y = tasks(truth(z))
    d = development()[0]
    rows = []
    scopes = {"all": np.ones(len(z["r"]), bool), "alone": z["alone"], "cold": z["cold"]}
    stat = {k: bootstrap(d, z["r"][m]) for k, m in scopes.items()}
    for s in SPLITS:
        main = tasks(read(z, s, "align"))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            a = tasks(read(z, s, k))
            for name, v in main.items():
                if k == "winner" and name != "win":
                    continue
                if k == "direct" and name not in ("hit", "late", "clean", "trade", "impact", "win"):
                    continue
                base = loss(y[name], a[name])
                score = loss(y[name], v)
                for scope, m in scopes.items():
                    if scope != "all" and name not in (
                        "view",
                        "center",
                        "fire",
                        "through",
                        "late",
                        "hit",
                        "trade",
                        "win",
                    ):
                        continue
                    if scope in ("cold", "alone") and s != "strict":
                        continue
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=name,
                            ref=k,
                            n=m.sum(),
                            events=y[name][m].sum(),
                            mean=v[m].sum() / m.sum(),
                            base=base[m].mean(),
                            score=score[m].mean(),
                            **stat[scope]((base - score)[m]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "onyxscore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and ref=='blind'").to_string(index=False))


if __name__ == "__main__":
    main()
