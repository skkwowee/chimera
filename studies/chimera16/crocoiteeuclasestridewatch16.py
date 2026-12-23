"""First spectator forecasts of who kills whom near a projected opening."""

import numpy as np
import pandas as pd
from crocoiteeuclaseclockpool16 import labels
from crocoiteeuclasestrideedge16 import FILE, GRID, LABEL, NET, OUT, SPLITS
from crocoiteeuclasestridescore16 import masks, sample


def main():
    rows = []
    z = sample()
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(LABEL) as l:
        flags, _ = masks(a, b, z)
        q, j, u = b["q"], b["j"], b["u"]
        n = len(np.unique(q))
        hit, kill = labels(z, b)
        actual = l["y"][:, :, 1] > 0
        np.testing.assert_array_equal(kill <= 64, actual)
        y = b["y"]
        for split in SPLITS:
            for mode in ("base", "source", "paired", "light", "direct"):
                pred = f[split + "_" + mode]
                edge = pred[:, 3:].reshape(len(q), 5, 3)
                name = edge[:, :, 1].argmax(1)
                right = actual[np.arange(len(q)), name]
                prob = edge[:, :, 1].max(1)
                order = np.lexsort((u, -prob, j, q))
                for scope in ("all", "entry", "stop", "fast"):
                    for cut in (0.10, 0.20, 0.30, 0.45):
                        ids = order[flags[scope][order] & (prob[order] >= cut)]
                        ids = ids[np.unique(q[ids], return_index=True)[1]]
                        if not len(ids):
                            continue
                        ok = ids[right[ids]]
                        lag = kill[ok, name[ok]]
                        bad = ids[~right[ids]]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                scope=scope,
                                cut=cut,
                                n=n,
                                alerts=len(ids),
                                coverage=len(ids) / n,
                                mean=prob[ids].mean(),
                                observed=right[ids].mean(),
                                correct=len(ok),
                                miss=len(bad),
                                other_death=y[bad, 1].sum(),
                                surviving_kill=((y[bad, 1] == 0) & (y[bad, 0] > 0)).sum(),
                                median_seconds=np.median(lag) / 64 if len(lag) else np.nan,
                                beyond_half=(lag > 32).sum(),
                                wounded=(hit[bad, name[bad]] <= 64).sum(),
                            )
                        )
                        if split == "strict" and mode == "source" and scope == "entry" and cut == 0.20:
                            for i in np.r_[ok[:3], bad[:3]]:
                                print(prob[i], kill[i, name[i]], hit[i, name[i]], y[i, 1], y[i, 0])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasestridewatch.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
