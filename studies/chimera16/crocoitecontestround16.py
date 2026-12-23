"""Fit round logits on training-only player predictions. Compare with
integrated probabilities using exactly the same outer shot rows."""

import numpy as np
import pandas as pd
from crocoitecontestlocal16 import FILE, INNER, OUT, TEN, development, g, packed, read, sample
from crocoitecontestscore16 import group
from crocoitecontestvalue16 import context, integrate, m, margin, score


def main():
    z = sample()
    d = development()[0]
    a = read()
    s, h, u, i = [a[k] for k in ("s", "h", "u", "i")]
    _, pressure, y, plan = context(z, d, s, h, u)
    idx = np.arange(len(s))
    duel = (np.arange(10) == u[:, None]) | (np.arange(10) == i[:, None])
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)
    rows = []
    with np.load(INNER) as inner, np.load(TEN) as f, np.load(FILE) as local:
        q, v = f["q"], f["v"]
        for k in ("s", "h"):
            np.testing.assert_array_equal(a[k], local[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            direct, board = integrate(pressure, y, cv, a["margin"], 11)
            pred = dict(direct=direct)
            cells = {}
            for mode in ("coupled", "dynamic", "enriched", "constant", "independent"):
                law = local[split + "_" + mode].astype(float)
                pred[mode] = (margin(law) * board).sum(1)
                cells[mode] = group(law)
            raw = f[split + "_full"][:, 0]
            trainpred = inner[split]
            for b, (train, test) in enumerate(zip(*cv, strict=True)):
                x, st = m.transform(pressure, train)
                xt = st(pressure[test])
                risk = packed(q, v, np.where(train[q], trainpred[b], raw), len(s))
                fight = (risk * duel) @ sign
                other = (risk * ~duel) @ sign
                blocks = dict(
                    total=risk @ sign,
                    roles=np.c_[fight, other],
                    fight=fight,
                    others=other,
                    detail=np.c_[risk[idx, u] * sign[u], risk[idx, i] * sign[i], other],
                )
                for name, features in blocks.items():
                    w = 4 * features
                    beta = m.logistic(np.c_[x, w[train]], y[train], penalty=120)
                    pred.setdefault(name, np.zeros(len(y)))[test] = m.expit(np.c_[xt, w[test]] @ beta)
            pred["blend"] = (pred["roles"] + pred["dynamic"]) / 2
            alternatives = {k: (pred[k] + pred["dynamic"]) / 2 for k in ("roles", "direct", "total", "fight", "others")}
            score(
                rows,
                d,
                plan,
                split,
                "paired",
                {k: ((p - y) ** 2)[:, None] for k, p in alternatives.items()},
                ["win"],
                "roles",
            )
            score(
                rows, d, plan, split, "round", {k: ((p - y) ** 2)[:, None] for k, p in pred.items()}, ["win"], "direct"
            )
            score(
                rows,
                d,
                plan,
                split,
                "role",
                {k: ((pred[k] - y) ** 2)[:, None] for k in ("total", "roles", "fight", "others", "detail")},
                ["win"],
                "roles",
            )
            target = np.eye(4)[a["cell"]]
            score(
                rows,
                d,
                plan,
                split,
                "fixed",
                {k: np.c_[((p - target) ** 2).sum(1), (p[:, 3] - target[:, 3]) ** 2] for k, p in cells.items()},
                ["cell", "both"],
                "dynamic",
            )
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontestround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
