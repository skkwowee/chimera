"""Exploratory combined log-odds adjustments after inspecting the individual development scores."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistscore16 import canonical, losses, score, units
from crocoiteeuclasemistvalue16 import FILE, OUT, SPLITS, load
from scipy.special import expit, logit


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    clean = canonical(r, t)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            k = split + "_"
            vals = {j[len(k) :]: logit(f[j].clip(1e-6, 1 - 1e-6)) for j in f if j.startswith(k)}
            a = vals["anchor"]
            q = vals["quarter"] - a
            sharp = vals["sharp"] - a
            late = vals["add_finish"] - a
            variants = dict(
                anchor=a,
                quarter=a + q,
                sharp=a + sharp,
                both=a + q + sharp,
                finish=a + q + sharp + late,
                minus=a - q - sharp,
                damped=a - 0.25 * q + sharp,
                offset=a - 0.05,
                center=a + q + sharp - 0.05,
            )
            plan = units(
                dict(r=ids), r, dict(all=r >= 0, canonical=clean, short=size.min(1) == 1, open=size.min(1) > 1)
            )
            costs = {name: losses(b["win"], expit(x)) for name, x in variants.items()}
            for ref in ("anchor", "sharp", "quarter"):
                score(
                    rows,
                    d,
                    plan if ref == "anchor" else {"all": plan["all"]},
                    split,
                    "scale",
                    costs,
                    ["win", "log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemistcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
