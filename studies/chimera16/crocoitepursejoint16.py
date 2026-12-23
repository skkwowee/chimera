"""Estimate P(plant | board, casualty path) on training rounds and
integrate over paths at test time. The same conditional approach is
used for win given plant and path. No future facts at inference."""

import numpy as np
import omphacitecue16 as m
from crocoitepursesite16 import ROOT, build, g, objective

FILE = ROOT / "crocoitepursejoint-win-local.npz"


def run(x, a, cv, prob, plant):
    y = a["win"]
    path = a["path"]
    t, c = a["t"], a["c"]
    clean = prob * (~a["illegal"])
    clean /= clean.sum(1, keepdims=True)
    gap = np.log((t.clip(0) + 0.5) / (c.clip(0) + 0.5))
    delta = np.stack(
        [
            4 * a["margin"],
            4 * (gap - gap[:, :1]),
            (a["margin"] == 0) * 2.0,
            np.broadcast_to(np.array([0, 0, 0, 2, 2, 2, 2, 0]), t.shape),
        ],
        2,
    )
    out = {}
    for train, test in zip(*cv, strict=True):
        i = np.flatnonzero(train)
        j = np.flatnonzero(test)
        xx, transform = m.transform(x, i)
        xt = transform(x[j])
        obs = delta[i, path[i]]
        n = xx.shape[1]
        p = m.logistic(np.c_[xx, obs], plant[i], penalty=120)
        post = m.expit((xt @ p[:n])[:, None] + delta[j] @ p[n:])
        pre = m.expit(xt @ m.logistic(xx, plant[i], penalty=120))
        alive = (t[j] > 0) & (c[j] > 0)
        post *= alive

        def save(k, v, j=j):
            out.setdefault(k, np.zeros_like(y))[j] = v

        save("plant", (post * clean[j]).sum(1))
        save("pre", pre)
        save("direct", m.expit(xt @ m.logistic(xx, y[i], penalty=120)))
        for label in (False, True):
            extra = 4 * plant[i, None] * label
            b = m.logistic(np.c_[xx, obs, extra], y[i], penalty=120)
            logit = (xt @ b[:n])[:, None] + delta[j] @ b[n:-1]
            for key, weight in [("joint", post), ("independent", pre[:, None])] if label else [("path", post)]:
                odds = m.expit(logit) * (1 - weight) + m.expit(logit + 4 * b[-1]) * weight
                odds = np.where(alive, odds, (c[j] == 0).astype(float))
                save(key, (odds * clean[j]).sum(1))
    return out


def main():
    z, d, a, x, preds = build()
    s = a["s"]
    b, make = objective(z, d, a)
    plant = (z["plant"][s] - z["t"][s] <= z["remaining"][s]).astype(float)
    b.update(s=s, plant=plant)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "full"):
            design = x["both"] if mode == "base" else np.c_[x["both"], make(mode)]
            result = run(design, a, (tr[:, s], te[:, s]), preds[split + "_both"], plant)
            b.update({split + "_" + mode + k: v for k, v in result.items()})
        print(split, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
