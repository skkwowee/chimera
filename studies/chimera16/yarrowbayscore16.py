"""Yarrowbay. Clock-balanced outside-player Brier, refit by split.

Primary is end state against Parallel, including no new contact. Scores
given a future sample are retrospective. Joint includes no sample.
"""

import numpy as np
import pandas as pd
from willowfinbank16 import BANK
from willowfinscore16 import FILE, OUT, bootstrap, development, first, outside
from yarrowbaynet16 import LABEL, MAIN, SPLITS, TEST, ending, path, target


def read(t, s, key):
    with np.load(path(s, key)) as f:
        for k in ("e", "r"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    x = p[:, 541:].reshape(len(p), 10, 64)
    q = x[:, :, :30].reshape(len(p), 10, 5, 3, 2)
    return dict(
        x=x,
        clock=x[:, :, :31],
        side=q.sum((2, 4)),
        pair=x[:, :, 31:35],
        turn=x[:, :, 35:39],
        finish=x[:, :, 39:46],
        joint=x[:, :, 46:],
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

    value = {k: brier(p[k], y[k]) for k in ("turn", "pair", "finish", "clock")}
    value.update({k: brier(complete(p[k]), y[k]) for k in ("side", "named", "delayed")})
    value["contact"] = (p["clock"][..., 30] - (y["named"] == 5)) ** 2
    value["fall"] = (p["death"] - (t["dt"] <= 128)) ** 2
    if p["joint"].any():
        value["joint"] = brier(complete(p["joint"]), y["joint"])
    for k, j in (("secure", 1), ("traded", 4)):
        value[k] = (p["finish"][..., j] - (y["finish"] == j)) ** 2
    for k, j in (("turn", 3), ("pair", 3), ("finish", 6)):
        value[k + "_given"] = brier(cond(p[k][..., :j]), y[k].clip(max=j - 1))
    return value


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(LABEL) as f:
        v = dict(f)
    with np.load(BANK) as f:
        finish = ending(t, v, f)
    y = dict(
        clock=target(v),
        side=v["status"],
        turn=v["turn"],
        finish=finish,
        pair=v["pair"],
        joint=np.where(finish < 6, v["pair"] * 6 + finish, 18),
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
        main = read(t, s, "chain")
        a = loss(t, y, main)
        for key in MAIN[1:] + (TEST if s == "strict" else ()):
            other = read(t, s, key)
            b = loss(t, y, other)
            for (scope, group, known), (i, w, stat) in masks.items():
                for task, l in a.items():
                    if task not in b or task.endswith("_given") != known:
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
                    if scope == "all" and group == "outside" and task == "finish":
                        print(s, key, score.mean(), ref.mean(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "yarrowbayscore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
