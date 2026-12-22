"""Xylia. Secondary GPU study of screen contacts and subsequent responses.

Primary is reaction for outside players including no contact, against
Flat. Conditional scores on actual new contacts are retrospective
diagnostics. Group by clock before resampling whole series. Personal
status is measured geometrically at quarter-second samples, not from
a player's screen recording. Positions, events and sight after impact
only enter evaluation. Development only.
"""

import numpy as np
import pandas as pd
from willowfinscore16 import FILE, OUT, bootstrap, development, first, outside
from xyliareact16 import LABEL, MAIN, SPLITS, TEST, path, target


def read(t, s, key):
    with np.load(path(s, key)) as f:
        for k in ("e", "r"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    x = p[:, 541:].reshape(len(p), 10, 40)
    q = x[:, :, :30].reshape(len(p), 10, 5, 3, 2)
    return dict(
        x=x,
        clock=x[:, :, :31],
        side=q.sum((2, 4)),
        turn=x[:, :, 31:35],
        fate=x[:, :, 35:40],
        named=q.sum((3, 4)),
        delayed=q[..., 1].sum(-1),
        death=p[:, :540].reshape(len(p), 10, 54)[:, :, 53],
        win=p[:, 540],
    )


def loss(t, y, p):
    def brier(x, k):
        return ((x - np.eye(x.shape[-1])[k]) ** 2).sum(-1)

    def complete(v):
        return np.concatenate([v, 1 - v.sum(-1, keepdims=True)], -1)

    def cond(v):
        return v / v.sum(-1, keepdims=True).clip(1.0e-10)

    value = {k: brier(p[k], y[k]) for k in ("turn", "fate", "clock")}
    value.update({k: brier(complete(p[k]), y[k]) for k in ("side", "named", "delayed")})
    value["contact"] = (p["clock"][..., 30] - (y["named"] == 5)) ** 2
    value["fall"] = (p["death"] - (t["dt"] <= 128)) ** 2
    for k, j in (("turn", 3), ("fate", 4)):
        value[k + "_given"] = brier(cond(p[k][..., :j]), y[k].clip(max=j - 1))
    return value


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(LABEL) as f:
        v = dict(f)
    y = dict(
        clock=target(v),
        side=v["status"],
        turn=v["turn"],
        fate=v["fate"],
        named=v["opp"],
        delayed=np.where(v["dt"] >= 64, v["opp"], 5),
    )
    d = development()[0]
    r = t["r"]
    k = np.arange(len(r))
    ids = first(r, t["clock"], -k)
    masks = {}
    for scope, ix in (("all", k), ("first", ids)):
        for name, m in (("outside", outside(t)), ("all", t["live"])):
            for known in (False, True):
                use = m & (v["opp"] < 5) if known else m
                i = ix[use[ix].any(1)]
                w = use[i] / use[i].sum(1, keepdims=True)
                masks[scope, name, known] = (i, w, bootstrap(d, r[i]))
    rows = []
    for s in (*SPLITS, "clean"):
        main = read(t, s, "joint")
        a = loss(t, y, main)
        for key in MAIN[1:] + (TEST if s == "strict" else ()):
            other = read(t, s, key)
            b = loss(t, y, other)
            for (scope, group, known), (i, w, stat) in masks.items():
                for task, l in a.items():
                    if task.endswith("_given") != known:
                        continue
                    score = (l[i] * w).sum(1)
                    ref = (b[task][i] * w).sum(1)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            group=group,
                            task=task,
                            ref=key,
                            n=len(i),
                            score=score.mean(),
                            base=ref.mean(),
                            **stat(ref - score),
                        )
                    )
                    if scope == "all" and group == "outside" and task == "turn":
                        print(s, key, score.mean(), ref.mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "xyliaresponse.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
