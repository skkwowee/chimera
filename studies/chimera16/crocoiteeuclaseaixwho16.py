"""Retrospective responder attribution with timing and target controls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrace16 import build, data, read, sat, store, weave
from crocoiteeuclasearlesfit16 import folds
from crocoiteeuclasesateentime16 import OUT, compare


def main(key="race", name="who", tests=None):
    b, d, src, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read(key, store)
    q = read("field", sat)
    order, reads, h, count, alt = build(a, l)
    r = a["r"][reads]
    hidden = np.bincount(h, q["wall"][order].any(1)) == 0
    cue = a["cues"][a["i"][order], :, a["v"][order]].any(1)
    sound = np.bincount(h, cue.any(1)) > 0
    move = read("field", store)["move"][order]
    settled = np.bincount(h, move[:, 6] * 180 > 5) == 0
    rows = []
    for mode, end in [("fast", 28), ("late", 60)]:
        y = l["delay"][order] <= end
        eligible = (reads < len(src)) & (count > 1) & (np.bincount(h, y) == 1)
        idx = np.flatnonzero(eligible)
        order0 = idx[np.argsort(a["tick"][reads[idx]])]
        first = order0[np.unique(r[order0], return_index=True)[1]]
        for k, _, _ in folds(b, src):
            prefix = k + mode
            models = {name[len(prefix) :]: x for name, x in z.items() if name.startswith(prefix)}
            models["uniform"] = 1 / count[h]
            vals = {}
            for tag, x in models.items():
                np.testing.assert_allclose(np.bincount(h, x), 1, atol=1e-6)
                vals[tag] = np.c_[np.bincount(h, (x - y) ** 2), -np.bincount(h, np.log(x.clip(1e-9)) * y)]
            plans = tests or [
                ("base", "uniform"),
                ("state", "base"),
                ("motion", "state"),
                ("motion", "rotate"),
                ("context", "motion"),
                ("context", "wrong"),
                ("cue", "context"),
                ("axis", "context"),
                ("axis", "old"),
                ("short", "base"),
                ("compact", "base"),
                ("compact", "motion"),
            ]
            for tag, take in [
                ("all", eligible),
                ("hidden", eligible & hidden),
                ("signals", eligible & hidden & sound),
                ("quiet", eligible & hidden & ~sound),
                ("settled", eligible & hidden & settled),
                ("three", eligible & hidden & (count >= 3)),
                ("first", np.isin(np.arange(len(reads)), first)),
            ]:
                if k == "strict_":
                    print(mode, tag, take.sum(), len(np.unique(r[take])))
                compare(rows, d, r, take, 0, mode + tag, k[:-1], vals, plans, ["brier", "log"])
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
