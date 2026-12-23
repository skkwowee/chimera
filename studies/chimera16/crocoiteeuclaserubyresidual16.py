"""Separate exposures also present with both cameras held fixed.
The retrospective subsets are never inputs or alert filters."""

import numpy as np
import pandas as pd
from crocoiteeuclaserubynet16 import FILE
from crocoiteeuclaserubyproxy16 import ANGLE, OUT, SPLITS, load
from crocoiteeuclaserubyproxy16 import FILE as PROXY
from crocoitefeedscore16 import score, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ANGLE) as f:
        y = f["open"].reshape(len(r), 50, 4)
        static = f["frozen"].reshape(len(r), 50, 4)
    anyevent = y.any(2)
    changed = anyevent & ~static.any(2)
    common = anyevent & static.any(2)
    late = changed & ~y[:, :, 0]
    sustained = changed & (y[:, :, 1:] & y[:, :, :-1]).any(2)
    truth = dict(changed=changed, common=common, late=late, sustained=sustained)
    rows = []
    for name, v in truth.items():
        print(name, v.sum(), v.any(1).sum(), len(np.unique(r[v.any(1)])))
    with np.load(FILE) as a, np.load(PROXY) as f:
        eligible = np.zeros_like(b["mask"])
        eligible[f["n"], f["i"], f["k"]] = f["now"][:, 12] == 0
        eligible = eligible.reshape(len(r), 50)
        for split in SPLITS:
            key = split + "_"
            bank = {
                mode: a[key + mode + "_aux"].reshape(len(r), 50)
                for mode in ("open", "frozen", "danger", "wrong", "kill")
            }
            bank["motion"] = f[key + "motion"].reshape(len(r), 50)
            bank["discount"] = bank["open"] / (0.1 + bank["frozen"])
            for name, v in truth.items():
                plan = units(dict(r=ids), r, {name: v.any(1)})
                val = {}
                for mode, p in bank.items():
                    pick = (p * eligible).argmax(1)
                    val[mode] = (~v[np.arange(len(r)), pick]).astype(float)[:, None]
                score(rows, d, plan, split, "given", val, ["miss"], "open")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserubyresidual.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
