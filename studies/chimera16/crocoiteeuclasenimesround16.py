"""Evaluate anchored branch transfers by role and by manpower."""

import pandas as pd
from crocoiteeuclaselyonlink16 import folds
from crocoiteeuclasenimesfit16 import data, read, store
from crocoiteeuclasenimeslink16 import tests
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    z = read("price", store)
    rows = []
    for k, _, _ in folds(b, src):
        for mode in ["role", "team", "rotate"]:
            vals = {
                name[len(k + mode) :]: ((x - z["y"]) ** 2)[:, None]
                for name, x in z.items()
                if name.startswith(k + mode)
            }
            vals.update(
                {tag + "ref": ((z[k + tag + "main"] - z["y"]) ** 2)[:, None] for tag in ["role", "team", "rotate"]}
            )
            for scope, mask in [("all", n["r"] >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
                plans = tests() + [(t, "tartan") for t in ["pair", "side", "late", "early"]]
                if mode == "role":
                    plans.extend([("roleref", "teamref"), ("roleref", "rotateref")])
                compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, plans, [mode])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenimesround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
