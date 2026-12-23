"""Check whether plant gains are confined to current C4 use or sites.
The early slice is defined exclusively by the current inventory."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitepurseaccess16 import FILE, SITE
from crocoitepursestate16 import FILE as STATE
from crocoitepursestate16 import development


def main():
    d = development()[0]
    rows = []
    with np.load(FILE) as b, np.load(SITE) as f, np.load(STATE) as a:
        np.testing.assert_array_equal(b["s"], f["s"])
        early = b["has"] & ~b["zone"] & ~b["active"] & b["alt"]
        masks = dict(
            all=b["s"] >= 0, early=early, drop=b["released"], lethal=b["lethal"], held=b["has"], inactive=~b["active"]
        )
        print([(k, v.sum()) for k, v in masks.items()])
        plan = units(dict(r=a["ids"]), a["r"], masks)
        y = b["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            np.testing.assert_array_equal(b[key + "all"], f[key + "full"])
            pred = {k[len(key) :]: b[k].astype(float) for k in b.files if k.startswith(key)}
            pred["base"] = f[key + "base"].astype(float)
            score(
                rows,
                d,
                plan,
                split,
                "access",
                {k: (v - y) ** 2 for k, v in pred.items()},
                ["four", "eight", "sixteen", "plant", "win"],
                "all",
            )
            for scope, mask in masks.items():
                eligible = mask & (pred["all"][:, 1] >= 0.5)
                if eligible.any():
                    rows.append(
                        dict(
                            panel="cal",
                            split=split,
                            scope=scope,
                            design="all",
                            n=eligible.sum(),
                            expected=pred["all"][eligible, 1].mean(),
                            observed=y[eligible, 1].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepurseaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
