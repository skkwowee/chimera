"""All-read joint death, exchange and winner forecast scores, with matched direct baselines."""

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
        np.load(store("mass")) as a,
        np.load(store("risk")) as risk,
        np.load(knell("price")) as price,
    ):
        q = a["q"]
        i = np.searchsorted(q, risk["row"])
        j = risk["slot"]
        keep = f["keep"][q]
        groups = units(dict(r=ids), r[q], dict(all=keep))
        people = units(dict(r=ids), r[q][i], dict(all=keep[i]))
        y = truth(f)[q]
        target = b["win"][q]
        for split in SPLITS:
            vals = {}
            person = {}
            direct = {}
            k = split + "_"
            joint = price[k + "joint"][q]
            direct["direct"] = losses(target, price[k + "direct"][q])
            for key in net:
                if not key.startswith(k) or not key.endswith("_law"):
                    continue
                tag = key[len(k) : -4]
                law = net[key]
                death = net[key[:-3] + "death"][i, j]
                pred = (law * joint).sum(1)
                direct[tag] = losses(target, pred)
                person[tag] = np.c_[(death - risk["cap"]) ** 2, (death - risk["label"]) ** 2]
                vals[tag] = np.c_[
                    ((law - y) ** 2).sum(1),
                    ((law - y)[:, [3, 7]].sum(1)) ** 2,
                    (law[:, 0] - y[:, 0]) ** 2,
                    ((law - y) @ SIDE) ** 2,
                    direct[tag],
                ]
            for tag in ("act", "range", "aim", "ready", "now", "wrong", "lag"):
                death = risk[k + tag + "_full"]
                person[tag] = np.c_[(death - risk["cap"]) ** 2, (death - risk["label"]) ** 2]
            for ref in ("base50", "now_cap50", "mixaim50"):
                score(rows, d, groups, split, "law", vals, ["exchange", "reply", "any", "net", "win", "log"], ref)
                score(rows, d, people, split, "slots", person, ["cap", "full"], ref)
            score(rows, d, groups, split, "direct", direct, ["win", "log"], "direct")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselumentest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
