"""Held actor scores. Compare rival supervision to pooling trained directly on player outcomes."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclaseexitgrid16 import ACTOR, NAMES, PAIR
from crocoiteeuclaseexitnet16 import FILE, development, sample
from crocoiteeuclasepathpool16 import connect


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ACTOR) as b, np.load(PAIR) as p:
        s, q = a["s"], a["q"]
        _, rev, pool = connect(p, a)
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, multiple=a["overlap"] >= 2, single=a["overlap"] == 1))
        y = a["y"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k] for k in a.files if k.startswith(key)}
            direct = pp.pop("direct")
            full = pp["full"]
            score(rows, d, groups, split, "actor", {k: (v - y) ** 2 for k, v in pp.items()}, NAMES, "full")
            old = b[key + "full"][:, [0, 1, 2, 9, 8, 3, 4]]
            m = {"actor": old, "full": full[:, :7], "blend": (old + full[:, :7]) / 2}
            score(
                rows, d, groups, split, "previous", {k: (v - y[:, :7]) ** 2 for k, v in m.items()}, NAMES[:7], "actor"
            )
            score(
                rows,
                d,
                groups,
                split,
                "direct",
                {k: (v[:, :3] - y[:, :3]) ** 2 for k, v in dict(full=full, direct=direct).items()},
                NAMES[:3],
                "full",
            )
            pair = p[key + "full"]
            paired = np.column_stack(
                [pool((pair[:, u] + pair[rev, v]) / 2) for u, v in [(6, 7), (7, 6), (0, 0), (3, 4)]]
            )
            ix = [0, 1, 3, 4]
            m = dict(pair=paired, full=full[:, ix], blend=(full[:, ix] + paired) / 2)
            score(
                rows,
                d,
                groups,
                split,
                "pair",
                {k: (v - y[:, ix]) ** 2 for k, v in m.items()},
                [NAMES[j] for j in ix],
                "pair",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
