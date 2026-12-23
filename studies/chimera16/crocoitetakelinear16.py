"""At the opening, compare earlier pre-aim, current aim and a low
dimensional regularized aiming baseline. Same horizon and combat state."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitecontestvalue16 import m
from crocoitetakeafter16 import FILE, NAMES, at, degrees, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, p, w, v, h, y, origin, aligned, ready = [
            f[k] for k in ("s", "p", "w", "v", "h", "y", "origin", "aligned", "ready")
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        hand = origin[:, 4] > 0
        plan = units(dict(r=ids), r, dict(all=s >= 0, returner=w == v, teammate=w != v, handoff=hand))
        x = z["x"][s, np.searchsorted(z["off"], h)]
        prev = at(z, 32)[s]
        idx = np.arange(len(s))
        old = degrees(prev)
        prior = np.c_[old[idx, w, p], old[idx, p, w]]
        gap = np.linalg.norm(x[idx, w, :3] - x[idx, p, :3], axis=1)

        def player(k):
            return np.c_[
                x[idx, k, 5:8],
                x[idx, k, 8].clip(0, 30),
                x[idx, k, 14] > 0,
                np.linalg.norm(x[idx, k, :3] - prev[idx, k, :3], axis=1),
            ]

        core = np.c_[h, w == v, gap, player(w), player(p)]

        def aim(angle):
            return np.c_[np.log1p(angle), np.exp(-angle / 4), np.exp(-angle / 20)]

        now = aim(aligned)
        before = aim(prior)
        inputs = dict(
            state=core,
            prior=np.c_[core, before],
            current=np.c_[core, now],
            both=np.c_[core, now, before],
            bare=np.c_[h, now],
        )
        indices = [0, 1, 4, 6]
        target = y[:, indices]
        names = [NAMES[i] for i in indices]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = dict(net=f[split + "_full"][:, indices].astype(float))
            for mode, mat in inputs.items():
                pred = np.zeros(target.shape)
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    xx, st = m.transform(mat, train)
                    xt = st(mat[test])
                    for j in range(len(indices)):
                        pred[test, j] = m.expit(xt @ m.logistic(xx, target[train, j], penalty=60))
                bank[mode] = pred
            score(
                rows, d, plan, split, "events", {k: (pred - target) ** 2 for k, pred in bank.items()}, names, "current"
            )
            for mode in ("current", "net"):
                for k in (2, 3):
                    pred = bank[mode][:, k]
                    for scope, mask in dict(all=s >= 0, handoff=hand).items():
                        for cut in (0.4, 0.5, 0.6, 0.7):
                            j = first(z, s, h, w, pred, mask, cut)
                            if not len(j):
                                continue
                            rows.append(
                                dict(
                                    panel="alerts",
                                    scope=scope,
                                    split=split,
                                    design=mode,
                                    endpoint=names[k],
                                    n=len(j),
                                    possible=len(plan[scope][0]),
                                    cut=cut,
                                    forecast=pred[j].mean(),
                                    hits=target[j, k].sum(),
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitetakelinear.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
