"""Sharp worst-case bounds for missing clocks at fixed fitted weights.
Each omitted read can change the paired squared error by at most one."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoiteeuclasepathnet16 import FILE, sample
from crocoitephenakiteroll16 import RAW


def main():
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(RAW) as b:
        q, j, u, s = a["q"], a["j"], a["u"], a["s"]
        clocks = np.arange(32, 129, 32)
        valid = (clocks < z["remaining"][s, None]) & (clocks + z["t"][s, None] < z["plant"][s, None])
        eligible = (b["x"][:, :16:4, :, 5] > 0) & valid[:, :, None]
        assert eligible[q, j, u].all()
        assert len(np.unique(q * 100 + j * 10 + u)) == len(q)
        current = eligible[:, :3].sum((1, 2))
        present = np.bincount(q, minlength=len(s))
        missing = current - present
        assert (missing >= 0).all()
        take = current > 0
        assert np.unique(z["r"][s]).size == len(s)
        for split in ("strict", "teams", "maps"):
            for name in ("none", "freeze", "old", "wrong"):
                for col, target in enumerate(("delayed", "within")):

                    def loss(mode, col=col, split=split):
                        return (a[split + "_" + mode][:, col].astype(float) - a["y"][:, col]) ** 2

                    total = np.bincount(q, weights=loss(name) - loss("full"), minlength=len(s))
                    center = np.mean(total[take] / current[take])
                    width = np.mean(missing[take] / current[take])
                    rows.append(
                        dict(
                            split=split,
                            control=name,
                            target=target,
                            rounds=take.sum(),
                            reads=current.sum(),
                            missing=missing.sum(),
                            missing_rounds=(missing > 0).sum(),
                            low=center - width,
                            high=center + width,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathbound.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
