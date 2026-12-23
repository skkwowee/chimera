"""First alert per round and cue stratum. Diagnostic spectator replay only."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlbank16 import compile_process, graph, partition
from crocoiteeuclasepearlsoft16 import forecasts, labels, load
from crocoiteeuclasequartzalert16 import FILE, OUT, SPLITS
from crocoiteeuclasequartzpeak16 import FILE as CUE
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    trade, streak, times, _, tie = labels(b, z)
    r = z["r"][b["s"]]
    t = z["t"][b["s"]]
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    with np.load(CUE) as f:
        peak = f["peak"][:, :, :, [1, 5, 7, 11]].max((1, 2, 3))
    with np.load(FILE) as a:
        for split in SPLITS:
            x, p = partition(a, split + "_peak", call, roster, parts)
            pred = dict(forecasts(x, p))["mix"][1][:, 0]
            for level, mask in dict(all=peak >= 0, active=peak > 1e-6, strong=peak > 0.1).items():
                for cut in (0, 0.08, 0.12, 0.20):
                    ix = first(r, t, mask & (pred >= cut), pred)
                    if not len(ix):
                        continue
                    hit = ix[trade[ix]]
                    miss = ix[~trade[ix] & ~tie[ix]]
                    rows.append(
                        dict(
                            split=split,
                            scope=level,
                            cut=cut,
                            alerts=len(ix),
                            coverage=len(ix) / len(np.unique(r)),
                            mean=pred[ix].mean(),
                            precision=len(hit) / len(ix),
                            hits=len(hit),
                            false=len(miss),
                            ties=tie[ix].sum(),
                            repeat=streak[miss].sum(),
                            few=(times[miss, 1] > 128).sum(),
                            first=np.median(times[hit, 0]) / 64 if len(hit) else np.nan,
                            second=np.median(times[hit, 1]) / 64 if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.12 and level == "active":
                        for j in np.r_[hit[:1], miss[streak[miss]][:1], miss[times[miss, 1] > 128][:1]]:
                            print(j, pred[j], peak[j], times[j, :2], trade[j], streak[j])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartzwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
