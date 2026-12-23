"""Separate training-time weights from round-level aggregation."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import BASE, curves, development, m, original, sample, scopes, setup
from crocoitefocusnet16 import FILE
from crocoiteracescore16 import score


def main():
    d = development()[0]
    z = sample()
    b = setup(z)[0]
    units = scopes(d, b)
    y = d.win.to_numpy()[b["r"]].astype(float)
    rows = []
    with np.load(FILE) as f, np.load(BASE) as h:
        for split in ("strict", "teams", "maps"):
            core = curves(h, b, split)
            pred = {k: core[k] for k in ("prior", "tree", "linear", "clean", "priced")}
            adjustment = core["prior"] - core["linear"]
            for k, p in curves(f, b, split).items():
                if k.endswith("_path"):
                    val = (original(p, 1) * core["w"]).sum(1)
                else:
                    val = p[:, 0]
                    pred[k + "_raw"] = val
                pred[k] = (val + adjustment).clip(0, 1)
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            score(rows, d, units, split, "change", loss, ["win"], "prior")
            for target in ("path", "direct"):
                sub = {k: v for k, v in loss.items() if k.endswith("_" + target)}
                score(rows, d, units, split, "weight", sub, ["win"], "rows_" + target)
            for scope, (_r, reduce) in units.items():
                if scope in ("round", "first", "gun"):
                    print(split, scope, sorted((round(float(reduce(v).mean()), 7), k) for k, v in loss.items())[:4])
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusweight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
