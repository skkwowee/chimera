"""Check attribution of round updates against matched direct fits and nested features."""

import numpy as np
import pandas as pd
from crocoiteeuclasepivotvalue16 import OUT, SPLITS, knell, merit, north, orbit, panel, score, store, units


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with (
        np.load(store("control")) as a,
        np.load(store("event")) as e,
        np.load(north("clock")) as c,
        np.load(orbit("net")) as reference,
        np.load(merit("factor")) as m,
        np.load(knell("price")) as price,
    ):
        st = e["state"]
        valid = keep & (st >= 0) & (st < 5)
        groups = units(dict(r=ids), r, dict(all=keep))
        plants = units(dict(r=ids), r, dict(plant=valid))
        y = b["win"][q]
        for split in SPLITS:
            k = split + "_"
            lumen = (price[k + "joint"][q] * m[k + "full_law"]).sum(1)
            soon = c[k + "carry"][:, 1]
            anchor = 1 - reference[k + "role120"][:, 0]
            pred = {key[len(k) :]: a[key] for key in a if key.startswith(k)}
            losses = {tag: ((v - y) ** 2)[:, None] for tag, v in pred.items()}
            score(rows, d, plants, split, "convert", losses, ["win"], "full")
            for tag in ("role60", "role120"):
                anchor2 = pred[tag]
                loss = {}
                for name, v in pred.items():
                    p = (lumen + soon * (v - anchor)).clip(0, 1)
                    p2 = (lumen + soon * (v - anchor2)).clip(0, 1)
                    loss[name] = np.c_[(p - y) ** 2, (p2 - y) ** 2]
                loss["lumen"] = np.repeat(((lumen - y) ** 2)[:, None], 2, 1)
                score(rows, d, groups, split, tag, loss, ["original", "matched"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
