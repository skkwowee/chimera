"""Peridot. Pair Onyx direction forecasts with all-five estimates.

Align by round, tick, victim, helper and check risk set and outcomes.
Compare the actor network, direct model and a fixed equal mixture
to Onyx on strict, team and map refits. Broad is exploratory.
"""

import numpy as np
import pandas as pd
from onyxcue16 import design, prepare, ridge
from peridotscore16 import OUT, SPLITS, bootstrap, development, load, read, tasks, truth


def main():
    z = load()
    a = prepare()
    m = (a["face"][:, 38, 5] > 0) & (a["lost"] > 38) & (a["shot"] > 38) & ~a["screen"].any(1)
    i, j = np.where(z["quiet"])
    assert len(i) == m.sum() == 3194
    idx = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "ally", "actor")]).get_indexer(
        pd.MultiIndex.from_arrays([z["r"][i], z["tick"][i], z["v"][i], j + 5 * z["side"][i]])
    )
    assert idx.min() >= 0 and len(np.unique(idx)) == len(i) and m[idx].all()
    y = np.c_[a["hit"] <= 128, a["trade"], a["shot"] <= 128]
    names = ["hit", "trade", "fire"]
    bank = ridge(design(a, 38)["lock"], y.astype(float), m, a["group"], a["folds"], 95, True)

    def get(p):
        q = tasks(p)
        return np.column_stack([q[k][i, j] for k in names])

    np.testing.assert_array_equal(get(truth(z)), y[idx])
    stat = bootstrap(development()[0], z["r"][i])
    rows = []
    for s in SPLITS:
        ref = bank[s][idx].clip(0, 1)
        pred = {
            k: get(read(z, s, k)) for k in ["chain", "direct", "independent"] + (["broad"] if s == "strict" else [])
        }
        pred["mix"] = (ref + pred["chain"]) / 2
        for name, p in pred.items():
            for q, key in enumerate(names):
                v = y[idx, q]
                b = (v - ref[:, q]) ** 2
                e = (v - p[:, q]) ** 2
                rows.append(
                    dict(
                        split=s,
                        task=key,
                        model=name,
                        n=len(i),
                        events=v.sum(),
                        expected=p[:, q].sum(),
                        base=b.mean(),
                        score=e.mean(),
                        **stat(b - e),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "peridotcheck.csv", index=False, float_format="%.10g")
    print(out.query("task=='hit'").to_string(index=False))


if __name__ == "__main__":
    main()
