"""Diagnostic conditional scores on future killers and prospective joint risks on all players."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclaseexitconditional16 import FILE as COND
from crocoiteeuclaseexitconditional16 import NAMES
from crocoiteeuclaseexitgrid16 import ACTOR
from crocoiteeuclaseexitnet16 import FILE, development, sample


def estimates(a, c, b, key):
    p = a[key + "full"].astype(float)
    direct = p[:, [8, 9, 10, 11, 6]]
    ratio = direct.copy()
    ratio[:, :3] /= direct[:, :3].sum(1, keepdims=True).clip(1e-10)
    ratio[:, 3] = (ratio[:, 3] / p[:, 0].clip(1e-10)).clip(0, 1)
    ratio[:, 4] /= (p[:, 5] + p[:, 6]).clip(1e-10)
    cond = c[key + "full"][:, :5]
    marg = p[:, 0, None] * cond
    old = b[key + "full"][:, 0, None]
    return dict(
        direct=direct,
        conditional=marg,
        blend=(direct + marg) / 2,
        actor=old * cond,
        prior=p[:, 0, None] * c[key + "prior"][:, :5],
    ), dict(full=cond, ratio=ratio, blend=(cond + ratio) / 2)


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(COND) as c, np.load(ACTOR) as b:
        s, q = a["s"], a["q"]
        y = c["y"]
        frag = a["y"][:, 0] > 0
        np.testing.assert_array_equal(y[:, :3].sum(1), frag)
        meta = dict(r=z["r"][s])
        plan = units(meta, q, dict(all=q >= 0, multiple=a["overlap"] >= 2))
        observed = units(meta, q, dict(killers=frag, overlap=frag & (a["overlap"] >= 2)))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            joint, ratio = estimates(a, c, b, key)
            pp = {k[len(key) :]: c[k] for k in c.files if k.startswith(key)}
            for panel, group, models, ref, n in (
                ("conditional", observed, pp, "full", 8),
                ("ratio", observed, ratio, "full", 5),
                ("joint", plan, joint, "direct", 5),
            ):
                score(rows, d, group, split, panel, {k: (v - y[:, :n]) ** 2 for k, v in models.items()}, NAMES[:n], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
