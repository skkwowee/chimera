"""Score exact opposing pairs and contact alert timing."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclasepathpair16 import FILE, NAMES, OUT, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        q, j, u, v, s, y = a["q"], a["j"], a["u"], a["v"], a["s"], a["y"]
        key = (4 * q + j) * 100 + 10 * u + v
        flip = np.searchsorted(key, (4 * q + j) * 100 + 10 * v + u)
        np.testing.assert_array_equal(flip[flip], np.arange(len(q)))
        np.testing.assert_array_equal(y[flip, :3], y[:, :3])
        np.testing.assert_array_equal(y[flip, 6], y[:, 7])
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, blind=a["blind"], visible=~a["blind"]))
        for split in ("strict", "teams", "maps"):
            tag = split + "_"
            pp = {k[len(tag) :]: a[k].astype(float) for k in a.files if k.startswith(tag)}
            costs = {k: (p - y) ** 2 for k, p in pp.items()}
            score(
                rows,
                d,
                groups,
                split,
                "pair",
                {k: p[:, 3:] for k, p in costs.items() if k != "direct"},
                NAMES[3:],
                "full",
            )
            score(rows, d, groups, split, "order", {k: p[:, :1] for k, p in costs.items()}, NAMES[:1], "full")
            sym = {k: ((p[:, :3] + p[flip, :3]) / 2 - y[:, :3]) ** 2 for k, p in pp.items()}
            score(rows, d, groups, split, "mutual", {k: p for k, p in sym.items() if k != "direct"}, NAMES[:3], "full")
            score(rows, d, groups, split, "first", {k: p[:, :1] for k, p in sym.items()}, NAMES[:1], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathduel.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
