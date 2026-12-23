"""Exact chain decomposition of victim-set log loss and prospective probability swaps."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import SIDE, V
from crocoiteeuclaseknellscore16 import load, load_data, losses, score, truth, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, groups, lumen, store


def main():
    b, z, d, _ = load()
    f, _ = load_data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("factor")) as a, np.load(knell("price")) as price, np.load(lumen("snap")) as snap:
        q = a["q"]
        keep = f["keep"][q]
        sets = a["sets"]
        count, side = groups(sets)
        died = (f["y"][q].astype(int) + f["follow"][q]) @ np.eye(10)[V]
        y = (sets == died[:, None]).all(2).astype(float)
        assert (y[keep].sum(1) == 1).all()
        target = truth(f)[q]
        g = units(dict(r=ids), r[q], dict(all=keep))
        sub = units(
            dict(r=ids),
            r[q],
            dict(event=keep & (died.sum(1) > 0), shot=keep & snap["all0_shot"], original=keep & ~snap["all0_shot"]),
        )
        for split in SPLITS:
            k = split + "_"
            vals = {}
            for name in ("base", "full", "count", "teams", "given", "identity", "balance", "noside"):
                p = a[k + name + "_mass"]
                law = a[k + name + "_law"]

                def nll(pred, actual):
                    return -np.log((pred * actual).sum(1).clip(1e-14))

                total = nll(p, y)
                number = nll(p @ count, y @ count)
                team = nll(p @ side, y @ side)
                pred = (price[k + "joint"][q] * law).sum(1)
                vals[name] = np.c_[
                    total,
                    number,
                    team - number,
                    total - team,
                    ((p - y) ** 2).sum(1),
                    ((law - target) ** 2).sum(1),
                    ((law - target)[:, [3, 7]].sum(1)) ** 2,
                    ((law - target) @ SIDE) ** 2,
                    losses(b["win"][q], pred),
                ]
                if name == "base":
                    print(split, (((p * y).sum(1) < 1e-14) & keep).sum())
            labels = ["setLog", "countLog", "sideLog", "identityLog", "set", "exchange", "reply", "net", "win", "log"]
            for ref in ("base", "full"):
                score(rows, d, g, split, "split", vals, labels, ref)
            score(rows, d, sub, split, "subset", {k: vals[k] for k in ("base", "full", "identity")}, labels, "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemeritaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
