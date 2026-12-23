"""Five-second C4 pickup among no-carrier landmarks with a known previous drop."""

import numpy as np
import pandas as pd
from crocoiteeuclasegaleground16 import DROP, OUT, SPLITS, ground, load
from crocoiteeuclasejadeeval16 import losses, m, score
from crocoitefeedscore16 import first, units


def main():
    b, z, d, plan = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    t = z["t"][s]
    active, extra = ground(b, z)
    with np.load(DROP) as f:
        y = f["recovered"].astype(float)
        age = f["age"]
    print(active.sum(), len(np.unique(r[active])), y[active].sum())
    slices = units(dict(r=ids), r, dict(active=active, new=active & (age == 0), old=active & (age > 0)))
    rows = []
    calls = []
    for split in SPLITS:
        vals = {}
        for key, v in extra.items():
            p = np.zeros(len(t))
            for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                use = tr & active
                xx, st = m.transform(b["state"], use)
                beta = m.logistic(np.c_[xx, 4 * v[use]], y[use], penalty=120)
                p[te] = m.expit(np.c_[st(b["state"][te]), 4 * v[te]] @ beta)
            vals[key] = losses(y, p)
            for cut in (0.35, 0.5, 0.65, 0.8):
                ix = first(r, t, active & (p >= cut), p)
                if not len(ix):
                    continue
                calls.append(dict(split=split, model=key, cut=cut, n=len(ix), hits=y[ix].sum(), mean=p[ix].mean()))
        for ref in ("time", "local"):
            score(rows, d, slices, split, "recover", vals, ["pickup", "log"], ref)
    for key, table in [("recover", rows), ("alert", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasegale" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
