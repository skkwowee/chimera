"""Leave one series out of the score without changing fitted forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, folds, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT, spool
from crocoiteeuclasevoilefuture16 import store as voile


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    r = o["r"][ix]
    core = o["core"][ix]
    z = read("decomp", store)
    rows = []
    for k, _, _ in folds(b, o["src"][ix]):
        vals = {name[len(k) :]: ((p - z["y"]) ** 2)[:, None] for name, p in z.items() if name.startswith(k)}
        tests = [
            ("matchedhalf", name)
            for name in vals
            if name != "matchedhalf" and (name.endswith("half") or name in ["direct", "prior", "priorD", "matched"])
        ] + [("direct", "priorD"), ("swapraw", "prior"), ("matched", "swapraw")]
        for scope, mask in [("all", core), ("multi", core & (o["live"][ix].reshape(-1, 2, 5).sum(2).min(1) > 1))]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["win"])
            ids, rev, num = np.unique(r[mask], return_inverse=True, return_counts=True)
            _, group = np.unique(d.series.to_numpy()[ids], return_inverse=True)
            for row, (one, two) in zip(rows[-len(tests) :], tests, strict=True):
                loss = np.bincount(rev, (vals[one] - vals[two])[mask, 0]) / num
                omit = (loss.sum() - np.bincount(group, loss)) / (len(ids) - np.bincount(group))
                row.update(minomit=omit.min(), maxomit=omit.max(), improve=sum(np.bincount(group, loss) < 0))
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisstable.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
