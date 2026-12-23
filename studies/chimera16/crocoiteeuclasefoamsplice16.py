"""Separate reply propensity from the chance that a second event occurs."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import OUT, score, truth, units
from crocoiteeuclasefoampath16 import SPLITS, ember, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ember("pair")) as f:
        keep = f["keep"]
        target = truth(f)
    y = target[:, [3, 7]].sum(1)
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("path")) as net:
        for split in SPLITS:

            def parts(tag, split=split):
                q = net[split + "_" + tag + "_law"][:, 3:].reshape(-1, 2, 4)
                total = q.sum(2)
                return total, q[:, :, 0] / total.clip(1e-20)

            v, a = parts("joint")
            w, h = parts("flat")
            vals = {}
            for name, mass, rate in (
                ("joint", v, a),
                ("flat", w, h),
                ("volume", w, a),
                ("identity", v, h),
                ("half", 0.5 * (v + w), 0.5 * (a + h)),
            ):
                p = (mass * rate).sum(1)
                vals[name] = np.c_[(p - y) ** 2, p, y, p**2, p * y]
                if split == "strict":
                    print(
                        name,
                        p[keep].mean(),
                        y[keep].mean(),
                        p[keep & (p >= 0.1)].mean(),
                        y[keep & (p >= 0.1)].mean(),
                        (keep & (p >= 0.1)).sum(),
                    )
            for ref in ("joint", "flat"):
                score(
                    rows, d, groups, split, "trade", vals, ["reply", "prediction", "observed", "square", "cross"], ref
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamsplice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
