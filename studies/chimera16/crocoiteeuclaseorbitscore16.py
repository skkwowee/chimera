"""Round-balanced series intervals for defuse given plant and joint forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclasenorthreplace16 import merit
from crocoiteeuclaseorbitgear16 import OUT, north, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    a = plant <= 768
    allrows = units(dict(r=ids), r, dict(all=keep))
    cond = units(dict(r=ids), r, dict(plant=keep & a))
    rows = []
    with (
        np.load(store("net")) as f,
        np.load(store("gear")) as g,
        np.load(north("end")) as end,
        np.load(merit("factor")) as m,
        np.load(knell("price")) as price,
    ):
        y = b["win"][q]
        target = g["defuse"]
        touch = g["touch"]
        blast = g["blast"]
        for split in SPLITS:
            k = split + "_"
            integral = (price[k + "joint"][q] * m[k + "full_law"]).sum(1)
            v = end[k + "carry"]
            p = v[:, 0]
            root = v[:, 2] + v[:, 3] * v[:, 5]
            old = 1 - v[:, 4]
            loss = {}
            full = {}
            for key in f:
                if not key.startswith(k):
                    continue
                name = key[len(k) :]
                direct, start, chain, det, flip = f[key].T
                loss[name] = np.c_[
                    (direct - target) ** 2,
                    (start - touch) ** 2,
                    (chain - target) ** 2,
                    (det - blast) ** 2,
                    (flip - target) ** 2,
                ]

                def calc(ct, root=root, p=p, old=old, integral=integral):
                    move = (integral + p * (old - ct)).clip(0, 1)
                    return np.c_[(p * ct - target) ** 2, (root + p * (1 - ct) - y) ** 2, (move - y) ** 2]

                full[name] = calc(direct)
                if name in ("roster120", "stock120", "hold120", "cue120"):
                    full[name + "Chain"] = calc(chain)
                    loss[name + "Chain"] = loss[name][:, [2, 1, 0, 3, 4]]
                    loss[name + "Flip"] = loss[name][:, [4, 1, 2, 3, 0]]
                if name == "broad120":
                    np.testing.assert_allclose(old[a], direct[a], atol=1e-6)
            for ref in ("broad120", "roster120", "stock120", "hold120", "cue120"):
                score(
                    rows, d, cond, split, "conditional", loss, ["defuse", "touch", "viaTouch", "blast", "reverse"], ref
                )
            score(rows, d, allrows, split, "transfer", full, ["joint", "round", "move"], "broad120")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseorbitscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
