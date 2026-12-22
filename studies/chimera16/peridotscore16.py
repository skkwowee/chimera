"""Peridot. Compare helper and team probabilities at a fixed +38 clock.

Brier is summed over states and averaged per eligible actor or
wound, with paired series intervals on held development predictions.
Original shooter identity and future actions are outcomes only.
"""

import numpy as np
import pandas as pd
from history16 import development
from peridotgear16 import MAIN, OUT, SPLITS, TEST, labels, load, path
from rotateroute16 import bootstrap


def truth(z):
    change = 1 + np.sign(z["them"] - z["us"])
    return np.c_[np.eye(48)[labels(z)].reshape(len(change), 240), z["win"], np.eye(3)[change]]


def read(z, s, k):
    with np.load(path(s, k)) as f:
        for col in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[col], z[col])
        return f["pred"].astype(float)


def tasks(p):
    a = p[:, :240].reshape(-1, 5, 4, 4, 3)
    return dict(
        joint=a.reshape(-1, 5, 48),
        time=a.sum((3, 4)),
        fire=a[:, :, 1:].sum((2, 3, 4)),
        early=a[:, :, 1].sum((2, 3)),
        hit=a[:, :, :, 2:].sum((2, 3, 4)),
        given=a[:, :, :, 1:].sum((2, 3, 4)),
        safe=a[:, :, :, 2:, [0, 2]].sum((2, 3, 4)),
        late=a[:, :, 2:, 2:].sum((2, 3, 4)),
        trade=a[:, :, :, :, 2].sum((2, 3)),
        loss=a[:, :, :, :, 1].sum((2, 3)),
        win=p[:, 240],
        change=p[:, 241:],
    )


def scopes(z):
    helper = np.arange(5)[None, :] != z["v"][:, None] % 5
    return dict(
        all=z["live"], quiet=z["quiet"], other=helper & z["live"] & ~z["quiet"], team=np.ones(len(helper), bool)
    )


def scores(z, model, s, ref, p, b, y, rows, stats):
    for scope, mask in scopes(z).items():
        for name in p:
            if (name in ("win", "change")) != (scope == "team") or name not in b:
                continue
            if ref == "winner" and name != "win":
                continue
            if scope != "team" and name in ("joint", "time", "given", "early", "loss") and scope != "all":
                continue
            a = p[name][mask]
            u = b[name][mask]
            v = y[name][mask]

            def loss(x, v=v):
                e = (x - v) ** 2
                return e if v.ndim == 1 else e.sum(1)

            ca, cb = loss(a), loss(u)
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    task=name,
                    model=model,
                    ref=ref,
                    n=len(v),
                    events=v.sum(),
                    expected=a.sum(),
                    base=cb.mean(),
                    score=ca.mean(),
                    **stats[scope](cb - ca),
                )
            )


def intervals(z):
    d = development()[0]
    return {scope: bootstrap(d, z["r"][np.where(m)[0]]) for scope, m in scopes(z).items()}


def main():
    z = load()
    y = tasks(truth(z))
    np.testing.assert_array_equal(y["trade"][z["live"]], z["trade"][z["live"]])
    np.testing.assert_array_equal(y["safe"], (z["hit"] <= 128) & (z["lost"] > 128))
    stat = intervals(z)
    rows = []
    for s in SPLITS:
        m = tasks(read(z, s, "chain"))
        for k in MAIN[1:] + (TEST if s == "strict" else ()):
            scores(z, "chain", s, k, m, tasks(read(z, s, k)), y, rows, stat)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "peridotscore.csv", index=False, float_format="%.9f")
    print(out.query("split=='strict' and ref=='blind'").to_string(index=False))


if __name__ == "__main__":
    main()
