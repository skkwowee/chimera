"""First spectator call per round restricted to visible-line changes or estimated flash recovery."""

import numpy as np
import pandas as pd
from crocoiteeuclasexylemdata16 import G, V
from crocoiteeuclasezephyrsequence16 import OUT, SPLITS, load, path, store, timeline


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 32
    with np.load(path("data")) as f:
        keep = f["32_valid"] & f["ok"]
        lag = f["lag"]
    with np.load(store("data")) as f:
        y = f["y"]
        u = f["32_utility"]
        masks = dict(smoke=u[:, :, 0] > 0, corner=u[:, :, 4] > 0, flash=f["32_expired"][:, G] & f["mask"])
    rows = []
    with np.load(store("net")) as net, np.load(store("early")) as early:
        for split in SPLITS:
            p = timeline(net, split, {})["clock"][0]
            stale = early[split + "_cue_64"]
            for name, mask in masks.items():
                index = (p * mask).argmax(1)
                i = np.arange(len(p))
                prob = p[i, index]
                hit = y[i, index] & (lag <= 64)
                rank = np.lexsort((b["killer"], ticks, ids))
                group = keep & mask.any(1)
                total = len(np.unique(ids[group]))
                for cut in (0, 0.05, 0.1, 0.2, 0.3):
                    q = rank[group[rank] & (prob[rank] >= cut)]
                    if not len(q):
                        continue
                    q = q[np.unique(ids[q], return_index=True)[1]]
                    yes = q[hit[q]]
                    rows.append(
                        dict(
                            split=split,
                            tag=name,
                            cut=cut,
                            n=len(q),
                            total=total,
                            hits=len(yes),
                            miss=len(q) - len(yes),
                            forecast=prob[q].mean(),
                            observed=hit[q].mean(),
                            stale=stale[q, index[q]].mean(),
                            lead=np.median((lag[yes] - 32) / 64) if len(yes) else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.1:
                        for a in (yes, q[~hit[q]]):
                            for j in a[:2]:
                                print(
                                    name,
                                    ids[j],
                                    ticks[j],
                                    G[index[j]],
                                    V[index[j]],
                                    stale[j, index[j]],
                                    prob[j],
                                    hit[j],
                                    lag[j],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrcases.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
