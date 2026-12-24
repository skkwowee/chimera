"""Paired checks against simple role heuristics and rotating the same inputs."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclaseorbitgear16 import OUT, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with (
        np.load(store("survive")) as a,
        np.load(store("gear")) as g,
        np.load(store("first")) as f,
        np.load(store("net")) as net,
    ):
        i, j = a["i"], a["j"]

        def total(v):
            return np.bincount(i, weights=v, minlength=len(q))

        count = total(np.ones(len(i)))
        multi = keep & g["touch"] & (count > 1)
        holding = total(g["kit"][i, j])
        groups = units(dict(r=ids), r, dict(multi=multi, one=multi & (holding == 1)))
        plants = units(dict(r=ids), r, dict(plant=keep & (plant <= 768)))
        for split in SPLITS:
            k = split + "_"
            defs = {}
            for name in ("role", "wrong", "race", "hold", "cue", "swap"):
                v = net[k + name + "120"]
                defs[name] = np.c_[(v[:, 0] - g["defuse"]) ** 2, (v[:, 3] - g["blast"]) ** 2]
            score(rows, d, plants, split, "party", defs, ["defuse", "blast"], "role")
            choices = {}
            for name in ("cue", "fake", "late", "pressure", "path", "holder", "role", "kit", "static", "velocity"):
                if name == "kit":
                    select = g["kit"][i, j]
                    p = np.where(holding[i] > 0, select / holding[i].clip(1), 1 / count[i])
                else:
                    p = f[k + name]
                m = np.full((len(q), 5), -np.inf)
                m[i, j] = p
                top = m.max(1)[i] == p
                miss = 1 - total(top * f["first"]) / total(top).clip(1)
                choices[name] = np.c_[miss, total((p - f["first"]) ** 2)]
            score(rows, d, groups, split, "first", choices, ["miss", "brier"], "cue")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseorbitaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
