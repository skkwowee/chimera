"""Paired series audit on board odds and risk to individual players."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitepursestate16 import FILE as STATE
from crocoitepursestate16 import development, plan
from crocoitepursevalue16 import FILE as VALUE
from crocoitepursevalue16 import RISK


def main():
    d = development()[0]
    rows = []
    with np.load(STATE) as f, np.load(VALUE) as b, np.load(RISK) as a:
        s = f["s"]
        np.testing.assert_array_equal(s, b["s"])
        y = f["win"]
        q = a["q"]
        plans = plan(f)
        masks = units(dict(r=f["ids"]), f["r"][q], dict(all=q >= 0, first=f["init"][q], late=f["thin"][q] <= 2))
        for split in ("strict", "teams", "maps"):

            def pred(bank, split=split):
                return {
                    k[len(split) + 1 :]: bank[k].astype(float)
                    for k in bank.files
                    if k.startswith(split + "_") and not k.endswith("_loss")
                }

            risk = {k: (v - a["y"]) ** 2 for k, v in pred(a).items()}
            score(rows, d, masks, split, "victim", risk, ["either", "first", "second", "fast"], "full")
            val = pred(f) | {"path" + k: v for k, v in pred(b).items()}
            costs = {k: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for k, v in val.items()}
            for ref in ("pathpressure", "pathboth", "pathallfull"):
                score(rows, d, plans, split, "odds", costs, ["win", "log"], ref)
            actual = b["actual"]
            score(
                rows,
                d,
                plans,
                split,
                "lost",
                dict(mean=actual**2, forecast=(b[split + "_loss"] - actual) ** 2),
                ["health", "gear", "armor", "strength"],
                "forecast",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepursescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
