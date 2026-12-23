"""Integrate only held-out plant and casualty probabilities."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagateprice16 import GROUP
from crocoiteeuclasegalenet16 import FILE, OUT, SPLITS, load, m, target, terms
from crocoiteeuclasejadeeval16 import MASK, PRED, losses, score
from crocoiteeuclasejadescale16 import shift

RESULT = OUT / "crocoiteeuclasegalescore-local.npz"


def predictions(b, split, pmf, a, f):
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    grid = np.indices((6, 6)).reshape(2, -1).T
    c = terms(size[:, None], np.minimum(grid[None], size[:, None]), b["state"][:, 0, None], "count")
    k = split + "_"
    base = f[k + "base"]
    agate = f[k + "agate"]
    for key in a.files:
        if not key.startswith(k) or not key.endswith("_direct"):
            continue
        name = key[len(k) : -7]
        p = k + name + "_"
        direct = m.expit(a[p + "direct"][:, 0])
        plant = m.expit(a[p + "plant"][:, 0])
        v = a[p + "price"]
        blend = m.expit(v[:, 0]) * (1 - plant) + m.expit(v.sum(1)) * plant
        x = a[p + "count"]
        count = (pmf * m.expit(x[:, :1] + np.einsum("ijk,ik->ij", c, x[:, 1:]))).sum(1)
        if name == "bare":
            np.testing.assert_allclose(count, base, atol=1e-6)
            np.testing.assert_allclose(direct, f[k + "bare"], atol=1e-6)
        yield name, dict(direct=direct, plant=plant, blend=blend, count=count, scaled=shift(count, agate, base, 4))


def evaluate(file=FILE, stem="score", refs=("bare", "team")):
    b, z, d, plan = load()
    rows = []
    out = {}
    with np.load(PRED) as f, np.load(file) as a, np.load(MASK) as g:
        n, mask = g["n"], g["m"]
        for split in SPLITS:
            k = split + "_"
            pmf = np.bincount(n * 36 + GROUP[mask], weights=g[k + "instant"], minlength=len(b["s"]) * 36).reshape(
                -1, 36
            )
            vals = {}
            for name, design in predictions(b, split, pmf, a, f):
                out.update({k + name + "_" + u: v for u, v in design.items()})
                vals[name] = np.column_stack(
                    [losses(target(b, z).astype(float) if u == "plant" else b["win"], v) for u, v in design.items()]
                )
            for ref in refs:
                score(
                    rows,
                    d,
                    {j: plan[j] for j in ("all", "first")},
                    split,
                    "objective",
                    vals,
                    [u + t for u in ("direct", "plant", "blend", "count", "scaled") for t in ("", "_log")],
                    ref,
                )
            print(split)
    np.savez(OUT / ("crocoiteeuclasegale" + stem + "-local.npz"), **out)
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasegale" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate()
