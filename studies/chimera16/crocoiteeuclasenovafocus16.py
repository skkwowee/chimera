"""Was risk assigned to the correct player in a tight or newly aligned duel?"""

import numpy as np
import pandas as pd
from crocoiteeuclasenovaaim16 import FILE as AIM
from crocoiteeuclasenovaready16 import FILE as READY
from crocoiteeuclasenovascore16 import OUT, SPLITS, load, losses, path, score, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    q, p = np.where(b["alive"])
    with np.load(AIM) as a, np.load(READY) as f:
        x = a["sight"][q, p]
        now = x[:, :, :6:2].max((1, 2)) >= np.exp(-1)
        soon = x[:, :, 6::2].max((1, 2)) >= np.exp(-1)
        fired = f["burst"][q, p, :, 6].max(1) > 0
    plan = units(dict(r=ids), r[q], dict(all=q >= 0, aligned=now, new=soon & ~now, neither=~now & ~soon, fired=fired))
    y = b["y"].any(2)[q, p].astype(float)
    print("aligned, new, neither", now.sum(), (soon & ~now).sum(), (~now & ~soon).sum())
    rows = []
    summary = []
    for split in SPLITS:
        costs = {}
        for mode in ("base", "sight", "full", "burst", "steady", "geometry"):
            with np.load(path("law" + mode)) as f:
                v = f[split + "_raw"][q, p]
                costs[mode] = losses(y, v)
                for scope, (index, reduce) in plan.items():
                    forecast, rate = reduce(np.c_[v, y]).mean(0)
                    summary.append(
                        dict(split=split, model=mode, scope=scope, rounds=len(index), forecast=forecast, rate=rate)
                    )
        score(rows, d, plan, split, "person", costs, ["death", "log"], "base")
    for stem, table in dict(focus=rows, level=summary).items():
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasenova" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
