"""Score prospective site, timing, destination and direct winner forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import OUT, losses, score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    groups = units(dict(r=ids), r, dict(all=keep))
    soon = plant <= 768
    target = np.eye(3)[site * soon]
    given = units(dict(r=ids), r, dict(soon=keep & soon))
    print(keep.sum(), (keep & soon).sum(), np.bincount((site * soon)[keep]))
    rows = []
    with np.load(store("net")) as a:
        for split in SPLITS:
            k = split + "_"
            direct = {}
            places = {}
            for key in a:
                if not key.startswith(k):
                    continue
                name = key[len(k) :]
                win, p, dest = a[key].T
                law = np.c_[1 - p, p * dest, p * (1 - dest)]
                direct[name] = np.c_[(p - soon) ** 2, ((law - target) ** 2).sum(1), losses(b["win"][q], win)]
                places[name] = np.c_[(dest - (site == 1)) ** 2, ((dest > 0.5) != (site == 1)).astype(float)]
            for ref in ("base", "site", "guard"):
                score(rows, d, groups, split, "direct", direct, ["soon", "law", "win", "log"], ref)
                score(rows, d, given, split, "destination", places, ["site", "error"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenorthscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
