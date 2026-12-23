"""Average both attacker orderings, then score the race."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitelapisnet16 import FILE as NET
from crocoitelapisrace16 import FILE, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q = a["q"]
        u, v = a["u"], a["v"]
        key = q * 100 + u * 10 + v
        rev = np.searchsorted(key, q * 100 + v * 10 + u)
        np.testing.assert_array_equal(rev[rev], np.arange(len(q)))
        y = np.eye(4)[a["truth"]]
        swap = [0, 2, 1, 3]
        np.testing.assert_array_equal(y, y[rev][:, swap])
        np.testing.assert_array_equal(y[:, 1], b["y"][:, 5])
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, unseen=~a["visible"]))
        for split in ("strict", "teams", "maps"):
            losses = {}
            first = {"multitask": (b[split + "_full"][:, 5:6] - y[:, 1:2]) ** 2}
            for mode in ("direct", "timing", "access", "ally", "shuffle", "single"):
                p = a[split + "_" + ("direct" if mode == "single" else mode)].astype(float)
                if mode != "single":
                    p = (p + p[rev][:, swap]) / 2
                error = (p - y) ** 2
                losses[mode] = np.c_[error.sum(1), error[:, 1], error[:, 0], -(y * np.log(p.clip(1e-12))).sum(1)]
                first[mode] = error[:, 1:2]
            score(rows, d, groups, split, "race", losses, ["joint", "first", "quiet", "nll"], "direct")
            score(rows, d, groups, split, "transfer", first, ["first"], "multitask")
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapisorder.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
