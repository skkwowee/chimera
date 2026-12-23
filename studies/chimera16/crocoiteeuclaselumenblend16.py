"""Apply a local specialist only to live wounds, testing shot-clock updates elsewhere."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import SIDE
from crocoiteeuclaseknellscore16 import load_data, losses, score, truth, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclaselumencap16 import OUT, SPLITS, load, store


def main():
    b, z, d, _ = load()
    f, _ = load_data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with (
        np.load(store("wide")) as net,
        np.load(store("snap")) as a,
        np.load(store("tree")) as tree,
        np.load(store("tilt")) as tilt,
        np.load(knell("price")) as price,
    ):
        q = a["q"]
        sel = np.isin(q, tree["q"])
        loc = np.searchsorted(tree["q"], q[sel])
        np.testing.assert_array_equal(tree["q"][loc], q[sel])
        keep = f["keep"][q]
        fresh = a["all0_shot"]
        groups = units(dict(r=ids), r[q], dict(all=keep))
        parts = units(dict(r=ids), r[q], dict(updated=keep & fresh & ~sel, original=keep & ~fresh & ~sel))
        y = truth(f)[q]
        target = b["win"][q]
        print(keep.sum(), (sel & keep).sum(), (keep & fresh & ~sel).sum(), (keep & ~fresh & ~sel).sum())
        for split in SPLITS:
            vals = {}
            k = split + "_"
            joint = price[k + "joint"][q]
            laws = {
                name: net[k + name + "_law"]
                for name in (
                    "base50",
                    "mixaim50",
                    "now_cap50",
                    "lag_full50",
                    "wrong_full50",
                    "range_full50",
                    "now_full50",
                )
            }

            def cost(law, joint=joint):
                pred = (law * joint).sum(1)
                return np.c_[
                    ((law - y) ** 2).sum(1),
                    ((law - y)[:, [3, 7]].sum(1)) ** 2,
                    (law[:, 0] - y[:, 0]) ** 2,
                    ((law - y) @ SIDE) ** 2,
                    losses(target, pred),
                ]

            for tag, law in laws.items():
                vals[tag] = cost(law)
            for tag in ("aimAll", "leanAll", "rangeAll", "aim"):
                for mode, x in (
                    ("alone", laws["base50"]),
                    ("wide", laws["now_cap50"]),
                    ("shot", np.where(fresh[:, None], laws["now_cap50"], laws["base50"])),
                ):
                    p = x.copy()
                    p[sel] = tilt[k + tag + "_law"][loc]
                    vals[tag + mode] = cost(p)
            names = ["exchange", "reply", "any", "net", "win", "log"]
            for ref in ("base50", "aimAllalone"):
                score(rows, d, groups, split, "combo", vals, names, ref)
            score(rows, d, parts, split, "subset", {tag: vals[tag] for tag in laws}, names, "base50")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselumenblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
