"""Round-balanced first contact and first kill diagnostics."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclasepivotevent16 import OUT, store


def top(p, y):
    ties = p == p.max(1, keepdims=True)
    return 1 - (ties * y).sum(1) / ties.sum(1)


def pair(p):
    return p[:, :25] + p[:, 25:]


def loss(p, y):
    x = pair(p)
    a = pair(y)
    q = x / x.sum(1, keepdims=True).clip(1e-12)
    n = len(p)
    t, c = [q.reshape(n, 5, 5).sum(j) for j in (2, 1)]
    u, v = [a.reshape(n, 5, 5).sum(j) for j in (2, 1)]
    dy = p - y
    e = dy.sum(1) ** 2
    return np.c_[(dy**2).sum(1) + e, e], np.c_[top(q, a), top(t, u), top(c, v), -(np.log(q.clip(1e-12)) * a).sum(1)]


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with np.load(store("event")) as ev, np.load(store("field")) as f, np.load(store("net")) as a:
        mask = f["mask"]
        uniform = mask / mask.sum(1, keepdims=True).clip(1)
        for label in ("hurt", "kill"):
            actual = ev[label]
            y = (actual[:, None] == np.arange(50)) * 1.0
            valid = keep & (plant <= 768) & (actual != -2)
            multi = valid & (actual >= 0) & (mask.sum(1) > 1)
            both = multi & (mask.reshape(-1, 5, 5).any(1).sum(1) > 1) & (mask.reshape(-1, 5, 5).any(2).sum(1) > 1)
            full = units(dict(r=ids), r, dict(all=valid))
            rank = units(dict(r=ids), r, dict(multi=multi))
            sub = units(dict(r=ids), r, dict(both=both, fresh=multi & f["updated"], early=multi & (plant >= 320)))
            print(label, valid.sum(), multi.sum(), both.sum())
            for split in SPLITS:
                k = split + "_" + label + "_"
                probs = {}
                pick = {"uniform": loss(np.c_[uniform, uniform] / 2, y)[1]}
                for name in a:
                    if name.startswith(k):
                        tag = name[len(k) :]
                        probs[tag], pick[tag] = loss(a[name].astype(float), y)
                for ref in ("distance", "path", "lane", "action"):
                    comp = {
                        "distance": ["stock", "site", "path", "lane", "action"],
                        "path": ["wrong", "motion", "lane", "action", "lag", "view"],
                        "lane": ["action", "view", "swap", "react"],
                        "action": ["swap", "react", "fake"],
                    }[ref]
                    opt = [ref, *comp]
                    score(rows, d, full, split, label, {k: probs[k] for k in opt}, ["brier", "event"], ref)
                    score(
                        rows,
                        d,
                        rank,
                        split,
                        label,
                        {k: pick[k] for k in [*opt, "uniform"]},
                        ["pairMiss", "tMiss", "ctMiss", "log"],
                        ref,
                    )
                score(
                    rows,
                    d,
                    sub,
                    split,
                    label,
                    {k: pick[k][:, :1] for k in ("distance", "wrong", "path", "lane", "action")},
                    ["pairMiss"],
                    "path",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
