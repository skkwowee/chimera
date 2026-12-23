"""Replay trade alerts. Select before inspecting label and tie status."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlsoft16 import FILE, OUT, SPLITS, forecasts, labels, load
from crocoiteeuclasepearltrio16 import SENSE, graph, order, triple
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    rows = []
    _, gun, *_ = order(b)
    parts = graph(b)[-3:]
    with np.load(FILE) as a, np.load(SENSE) as h:
        for split in SPLITS:
            k = split + "_step"
            prob = {m: y[:, 0] for m, (_, y) in forecasts(a[k], a[k + "_order"]) if m in ("mix", "raw")}
            _, actor = triple(h[k + "_seq"], parts)
            chosen = actor.argmax(1)
            confidence = actor.max(1) / actor.sum(1).clip(1e-100)
            prob["ordered"] = actor.sum(1)
            for name, p in prob.items():
                for cut in (0.08, 0.12, 0.2):
                    ix = first(r, t, p >= cut, p)
                    hit = ix[trade[ix]]
                    miss = ix[~trade[ix] & ~tie[ix]]
                    rows.append(
                        dict(
                            split=split,
                            mode=name,
                            cut=cut,
                            alerts=len(ix),
                            coverage=len(ix) / len(np.unique(r)),
                            mean=p[ix].mean(),
                            precision=len(hit) / len(ix),
                            hits=len(hit),
                            false=len(miss),
                            ties=tie[ix].sum(),
                            actor_hits=(chosen[hit] == gun[hit, 1]).sum(),
                            actor_mean=confidence[hit].mean(),
                            streak=streak[miss].sum(),
                            few=(times[miss, 1] > 128).sum(),
                            first=np.median(times[hit, 0]) / 64,
                            second=np.median(times[hit, 1]) / 64,
                        )
                    )
                    if split == "strict" and cut == 0.12 and name in ("mix", "ordered"):
                        for j in np.r_[
                            hit[chosen[hit] == gun[hit, 1]][:1],
                            hit[chosen[hit] != gun[hit, 1]][:1],
                            miss[streak[miss]][:1],
                        ]:
                            print(name, j, p[j], times[j, :2], trade[j], streak[j], confidence[j], chosen[j], gun[j, 1])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
