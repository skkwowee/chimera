"""Score cue ablations only on sound-covered rounds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclasegarnetscore16 import BOARD, NET, OUT, SIDE, SPLITS, load, losses, price, score
from crocoiteeuclasegarnetsound16 import FILE as SOUND
from crocoiteeuclasegarnetsound16 import MODES


def main():
    rows = []
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    y = b["y"].any(2).astype(float)
    with np.load(NET) as f, np.load(BOARD) as c, np.load(SOUND) as a:
        ok = a["available"]
        steps = (b["x"][:, :, :, 30] > 0).any((1, 2))
        view = (b["x"][:, :, :, 4] > 0).any((1, 2))
        plan = units(dict(r=ids), r, dict(all=ok, step=ok & steps, hidden=ok & steps & ~view))
        print(ok.sum(), (ok & steps).sum(), (ok & steps & ~view).sum())
        for split in SPLITS:
            key = split + "_"
            pp = {k: a[key + k].astype(float) for k in MODES}
            pp["sound"] = f[key + "neural"].mean(0).astype(float)
            costs = {
                k: np.c_[
                    ((v - y) ** 2).sum(1), ((v - y) @ SIDE) ** 2, losses(b["win"], price(v, c[key + "base_table"]))
                ]
                for k, v in pp.items()
            }
            for ref in ("sound", "hit"):
                score(rows, d, plan, split, "emissions", costs, ["dead", "swing", "win", "nll"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetlisten.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
