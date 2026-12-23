"""Attribute the eight-second difference to probability shifts relative to open.
Hold other event terms fixed. This is an algebraic ablation, not a causal claim."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import BASE, FILE, OLD, curves, development, labels, m, original, sample, scopes, setup
from crocoitefocuscontrol16 import FILE as CONTROL
from crocoiteracescore16 import score


def main():
    d = development()[0]
    z = sample()
    b, _, _, lag = setup(z)
    units = scopes(d, b)
    y = d.win.to_numpy()[b["r"]].astype(float)
    obs = original(np.eye(14)[labels(d, z, b, lag)], 1)
    rows = []
    with np.load(CONTROL) as f, np.load(BASE) as h, np.load(FILE) as cm, np.load(OLD) as old:
        for split in ("strict", "teams", "maps"):
            core = curves(h, b, split)
            raw = curves(f, b, split)
            match = curves(cm, b, split)
            direct = (match["direct"][:, 0] + raw.pop("direct")[:, 0]) / 2
            raw["base"] = curves(old, b, split)["base"]
            ps = {k: original(p, 1) for k, p in raw.items()}
            ps["pool"] = core["p"]
            ps["grouped"] = original((match["grouped"] + match["grouped_repeat"]) / 2, 1)
            w = core["w"]
            adj = core["prior"] - core["linear"]
            pred = dict(
                prior=core["prior"],
                linear=core["linear"],
                net=direct,
                net_adjust=direct + adj,
                priced=core["priced"],
                clean=core["clean"],
            )
            for k, p in ps.items():
                pred[k] = adj + (w * p).sum(1)
            np.testing.assert_allclose(pred["pool"].clip(0, 1), core["tree"])
            for j, key in enumerate(("plant", "ct", "t")):
                effect = (ps["pool"][:, j] - ps["grouped"][:, j]) * (w[:, j] - w[:, 3])
                pred["revert_" + key] = pred["pool"] - effect
                pred["only_" + key] = pred["grouped"] + effect
            loss = {k: ((p.clip(0, 1) - y) ** 2)[:, None] for k, p in pred.items()}
            score(rows, d, units, split, "pricing", loss, ["win"], "pool")
            score(rows, d, units, split, "geometry", {k: loss[k] for k in raw}, ["win"], "base")
            err = {k: np.c_[(v - obs) ** 2, ((v - obs) ** 2).sum(1)] for k, v in ps.items()}
            score(rows, d, units, split, "paths", err, ["plant", "ct", "t", "open", "sum"], "base")
            for k, v in pred.items():
                rows.append(
                    dict(
                        panel="bounds",
                        split=split,
                        scope="rows",
                        design=k,
                        n=len(y),
                        low=(v < 0).sum(),
                        high=(v > 1).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusomit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
