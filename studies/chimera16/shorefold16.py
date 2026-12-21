"""Repeat the personal step comparison on team, map and additional refits.
Same features, clipping and regularization as shoreview. Reproduce the
strict estimates, then vary the exclusion and test cohorts only.
"""

import numpy as np
import pandas as pd
from crestview16 import targets
from history16 import OUT, development, load_forecasts
from pressmatch16 import compare
from shoreview16 import assemble
from strandfit16 import SPLITS
from volleyfirst16 import folds


def main():
    d, h = development()[:2]
    t, x, forms = assemble(d, h)
    r = t["r"]
    labels = np.column_stack([(v > 0) & (v <= 128) for v in targets(t).values()]).astype(float)
    names = ["clock", "team", "raw", "discount", "radar", "counts", "lag", "wrong", "react"]
    cols = np.unique(np.concatenate([forms[k] for k in names]))
    use = {k: np.searchsorted(cols, forms[k]) for k in names}
    x = np.ascontiguousarray(x[:, cols])
    _, row, g = np.unique(d.groupby(["series", "demo"]).ngroup().to_numpy()[r], return_index=True, return_inverse=True)
    block = [np.flatnonzero(g == j) for j in range(len(row))]
    gram = np.stack([x[a].T @ x[a] for a in block])
    score = np.stack([x[a].T @ labels[a] for a in block])
    n = len(load_forecasts()[0])
    rows = []
    for s in SPLITS:
        test, groups = folds(d, r[row], n, s)
        preds = {k: np.zeros_like(labels) for k in names}
        seen = np.zeros(len(r), bool)
        for tr, te in groups:
            ids = np.concatenate([block[j] for j in np.flatnonzero(te)])
            assert not seen[ids].any() and not tr[g[ids]].any()
            seen[ids] = True
            A = gram[tr].sum(0)
            b = score[tr].sum(0)
            for k, c in use.items():
                reg = 20 * np.eye(len(c))
                reg[0, 0] = 0
                p = np.linalg.solve(A[np.ix_(c, c)] + reg, b[c])
                preds[k][ids] = (x[np.ix_(ids, c)] @ p).clip(0, 1)
        np.testing.assert_array_equal(seen, test[g])
        q = t["quiet"] & seen
        f = d.iloc[r[q]]
        w = np.full(len(f), 1 / len(f))
        for j, task in enumerate(["hurt", "death"]):
            new = preds["discount"][:, j]
            if s == "strict":
                with np.load(OUT / "shoreview-local.npz") as z:
                    np.testing.assert_allclose(new, z[task + "_discount"], atol=1e-8)
            for k in names:
                if k == "discount":
                    continue
                rows.append(dict(split=s, task=task, ref=k, **compare(f, labels[q, j], preds[k][q, j], new[q], w)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shorefold.csv", index=False)
    print(df.query("task=='hurt' and ref in ['clock','raw','counts']").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
