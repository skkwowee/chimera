"""Joint scores for competition between new exposures and gun damage."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import load, score
from crocoiteeuclasezirconfocus16 import CUE, FILE, MODES, OUT, SPLITS
from crocoiteeuclasezirconnet16 import ANGLE
from crocoiteeuclasezirconnet16 import FILE as NET
from crocoitefeedscore16 import units


def outcomes(b):
    with np.load(ANGLE) as a:
        actual = a["actual"]
        eligible = a["eligible"]
        hit = eligible & ~actual.any(-1) & (np.minimum(b["give"], b["take"]) <= 32)
        inc = b["give"] <= b["take"]
        return np.stack([actual[..., 0], a["delayed"], hit & inc, hit & ~inc], -1).reshape(-1, 50, 4)


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    y = outcomes(b)
    rows = []
    with np.load(CUE) as c:
        shared = c["same"][..., 4].reshape(-1, 50) > 0.03
        alt = c["different"][..., 4].reshape(-1, 50) > 0.03
        openangle = c["same"][..., 1].reshape(-1, 50) > 0
    scope = units(dict(r=ids), r, dict(shared=shared.any(1), different=alt.any(1), away=(shared & openangle).any(1)))
    with np.load(FILE) as a, np.load(NET) as f:
        for split in SPLITS:
            key = split + "_"
            modes = {k: a for k in MODES}
            modes.update({k: f for k in ("duel", "weak", "strong")})
            val = {}
            for name, cache in modes.items():
                p = cache[key + name + "_aux"].astype(float).reshape(y.shape)
                assert p.max() <= 1 and p.min() >= 0 and p.sum(2).max() < 1.000001
                fields = ((p - y) ** 2).sum(1)
                none = ((p - y).sum(2) ** 2).sum(1)
                risk = p[:, :, :3].sum(2)
                truth = y[:, :, :3].any(2)
                val[name] = np.c_[
                    fields, fields.sum(1) + none, ((risk - truth) ** 2).sum(1), ((risk - truth) ** 2 * shared).sum(1)
                ]
            for ref in ("blank", "same"):
                score(
                    rows,
                    d,
                    {"all": plan["all"], **scope},
                    split,
                    "pair",
                    val,
                    ["early", "delayed", "incoming", "outgoing", "joint", "danger", "shared_danger"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezirconscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
