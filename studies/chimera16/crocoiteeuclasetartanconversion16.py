"""Diagnostic scorer with observed pair and clock. Oracle labels stay out of deployable forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT, compare
from crocoiteeuclasetartanfit16 import data, folds, pairs, read, store, weave


def main():
    b, d, src, n, *_ = data()
    z = read("prior", store)
    a = read("data", weave)
    e, rev, yes, y = pairs(a)
    i = a["i"][e]
    key = a["r"][i].astype(np.int64) * 10**7 + a["tick"][i] + a["dt"][i]
    idx = np.flatnonzero(yes & (i < len(src)))
    order = idx[np.argsort(a["tick"][i[idx]])]
    first = order[np.unique(key[order], return_index=True)[1]]
    tests = []
    for gap in ["0", "1", "8", "16"]:
        tests.extend(
            [
                ("integrated" + gap, "direct"),
                ("occurs" + gap, "integrated" + gap),
                ("oracle" + gap, "occurs" + gap),
                ("oracle" + gap, "direct"),
            ]
        )
    rows = []
    for k, _, _ in folds(b, src):
        vals = {tag[len(k) :]: ((q - y) ** 2)[:, None] for tag, q in z.items() if tag.startswith(k)}
        for scope, pick in [("first", first), ("all", idx), ("delayed", idx[a["dt"][i[idx]] > 32])]:
            compare(rows, d, a["r"][i], np.isin(np.arange(len(i)), pick), 0, scope, k[:-1], vals, tests, ["direction"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartanconversion.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
