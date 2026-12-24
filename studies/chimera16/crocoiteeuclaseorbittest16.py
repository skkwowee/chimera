"""Measure defender assignment conditional on plant or on known future detonation."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclaseorbitgear16 import OUT, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with np.load(store("survive")) as a, np.load(store("gear")) as g, np.load(store("net")) as net:
        i, j, y = a["i"], a["j"], a["y"]
        count = np.bincount(i, minlength=len(q))
        survivors = np.bincount(i, weights=y, minlength=len(q))
        partial = keep & (survivors > 0) & (survivors < count)
        print("mixed", partial.sum(), len(np.unique(r[partial])))
        for split in SPLITS:
            k = split + "_"
            blast = net[k + "role120"][:, 3]
            for label, mask in [("plant", plant <= 768), ("blast", g["blast"])]:
                start = k + label + "_"
                sm = units(dict(r=ids), r[i], dict(all=(keep & mask)[i], mixed=partial[i]))
                rank = units(dict(r=ids), r, dict(mixed=partial))
                loss = {}
                choice = {}
                for key in a:
                    if not key.startswith(start):
                        continue
                    name = key[len(start) :]
                    p = a[key]
                    loss[name] = ((p - y) ** 2)[:, None]
                    matrix = np.full((len(q), 5), -1.0)
                    matrix[i, j] = p
                    best = matrix[i, j] == matrix.max(1)[i]
                    chance = np.bincount(i, weights=y * best, minlength=len(q)) / np.bincount(
                        i, weights=best, minlength=len(q)
                    ).clip(1)
                    choice[name] = (1 - chance)[:, None]
                    if label == "plant":
                        chain = blast[i] * a[k + "blast_" + name]
                        loss[name + "Chain"] = ((chain - y) ** 2)[:, None]
                for ref in ("role", "path", "cue"):
                    score(rows, d, sm, split, label, loss, ["slot"], ref)
                    score(rows, d, rank, split, label, choice, ["topMiss"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseorbittest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
