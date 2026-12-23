"""Does prospective quiet gun damage improve death, exchange and round forecasts?"""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import load, load_data, losses, score, truth, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclaselumenwide16 import adjust
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, lumen, store


def attacks(net, k, v, i, j):
    for name in ("aim", "range", "wrong", "lag", "link", "swap"):
        tag = k + ("range" if name == "swap" else name)
        target = net[tag + "_target"]
        hit = net[(k + "aim" if name == "swap" else tag) + "_hit"]
        none = np.ones((len(v["q"]), 10))
        np.multiply.at(none, v["i"], 1 - target * hit[:, None])
        yield name, 1 - none[i, j]


def main():
    b, z, d, _ = load()
    f, _ = load_data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("quiet")) as a:
        v = dict(a)
    with (
        np.load(store("net")) as net,
        np.load(store("conditional")) as cond,
        np.load(lumen("mass")) as bank,
        np.load(lumen("risk")) as risk,
        np.load(knell("price")) as price,
    ):
        q = bank["q"]
        i = np.searchsorted(q, risk["row"])
        j = risk["slot"]
        keep = f["keep"][q]
        groups = units(dict(r=ids), r[q], dict(all=keep))
        people = units(dict(r=ids), r[q][i], dict(all=keep[i]))
        y = truth(f)[q]
        for split in SPLITS:
            k = split + "_"
            hits = dict(attacks(net, k, v, i, j))
            slot = {}
            vals = {}
            for name in ("now", "range"):
                base = risk[k + name + "_cap"]
                tag = k + name + "_"
                direct = cond[tag + "event"]
                p = cond[tag + "damage"]
                for version, h in (("base", direct), ("direct", direct), *hits.items()):
                    if name == "range" and version not in ("base", "direct", "aim"):
                        continue
                    death = base if version == "base" else p[:, 0] + h * (p[:, 1] - p[:, 0])
                    label = name + version
                    slot[label] = np.c_[
                        (h - cond["event"]) ** 2, (death - risk["cap"]) ** 2, (death - risk["label"]) ** 2
                    ]
                    target = np.zeros((len(q), 10))
                    target[i, j] = death
                    law, _ = adjust(bank[split], bank["matrix"], target, 0.5)
                    pred = (law * price[k + "joint"][q]).sum(1)
                    vals[label] = np.c_[
                        ((law - y) ** 2).sum(1), ((law - y)[:, [3, 7]].sum(1)) ** 2, losses(b["win"][q], pred)
                    ]
            for ref in ("nowbase", "nowaim", "rangebase"):
                score(rows, d, people, split, "risk", slot, ["hit", "cap", "full"], ref)
                score(rows, d, groups, split, "path", vals, ["exchange", "reply", "win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemeritjoin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
