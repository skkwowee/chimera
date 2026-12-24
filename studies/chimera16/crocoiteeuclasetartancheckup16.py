"""Against earlier direct forecasts, compare absolute event timing and conditional direction."""

import numpy as np
import pandas as pd
from crocoiteeuclasesateentime16 import OUT, calico, compare, data, folds, losses, read, weave
from crocoiteeuclasetartanjoint16 import models
from crocoiteeuclasetartanlink16 import bank, pairs, store


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    bundle = bank()
    wide = read("wide", store)
    control = read("control", store)
    direct = read("direct", calico)
    e, rev, yes, y = pairs(a)
    i = a["i"]
    j = i[e]
    actual = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    key = a["r"][j].astype(np.int64) * 10**7 + a["tick"][j] + a["dt"][j]
    ids = np.flatnonzero(yes & (j < len(src)))
    order = ids[np.argsort(a["tick"][j[ids]])]
    first = order[np.unique(key[order], return_index=True)[1]]
    rows = []
    for k, _, _ in folds(b, src):
        opts = dict(models(a, k, bundle, wide, control))
        allq = {tag: opts[tag] + bundle[2][k + "focusearly"] for tag in ["race", "safe", "blend", "gatepath"]}
        allq["direct"] = direct[k + "motion"]
        tests = [("blend", "direct"), ("blend", "race"), ("safe", "direct"), ("gatepath", "direct")]
        vals = {}
        direction = {}
        for tag, q in allq.items():
            err = losses(q, e, rev, i, actual)
            p = q[e] + q[rev]
            share = q[e] / p
            direction[tag] = ((share - y) ** 2)[:, None]
            signed = np.bincount(j, q[e] - q[rev])
            truth = np.bincount(j, actual[e].astype(float) - actual[rev])
            np.testing.assert_allclose(err[:, 1], 1.5 * err[:, 0] + 0.5 * (signed - truth) ** 2, atol=1e-10)
            vals[tag] = np.c_[err, (signed - truth) ** 2][: len(src)]
        for tag, m in [("all", n["r"] >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], m, 0, tag, k[:-1], vals, tests, ["time", "side", "pair", "order", "signed"])
        compare(
            rows, d, a["r"][j], np.isin(np.arange(len(j)), first), 0, "first", k[:-1], direction, tests, ["direction"]
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartancheckup.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
