"""Earliest round-level quiet-attacker bookmarks for offline review."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import load
from crocoiteeuclasemeritfactor16 import OUT, SPLITS, store


def main():
    b, z, d, _ = load()
    with np.load(store("quiet")) as f:
        v = dict(f)
    u = b["s"][v["q"][v["i"]]]
    ids = z["r"][u]
    ticks = z["t"][u] + 224
    y = v["order"]
    n = len(np.unique(ids))
    rows = []
    with np.load(store("net")) as net:
        for split in SPLITS:
            for name in ("aim", "wrong", "range", "lag"):
                k = split + "_" + name + "_"
                target = net[k + "target"]
                choice = target.argmax(1)
                for end, kind in ((32, "hit"), (64, "long")):
                    if k + kind not in net:
                        continue
                    p = net[k + kind] * target.max(1)
                    valid = (v["time"] > end) | (y.sum(1) == 1)
                    yes = (v["time"] <= end) & y[np.arange(len(y)), choice]
                    for cut in (0.05, 0.1, 0.2, 0.3):
                        q = np.flatnonzero(p >= cut)
                        q = q[np.lexsort((v["j"][q], -p[q], ticks[q], ids[q]))]
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        a = q[valid[q]]
                        hit = a[yes[a]]
                        lead = v["time"][hit] / 64
                        rows.append(
                            dict(
                                split=split,
                                model=name,
                                end=end,
                                cut=cut,
                                total=n,
                                n=len(q),
                                hit=len(hit),
                                miss=len(a) - len(hit),
                                ambiguous=len(q) - len(a),
                                predicted=p[a].mean() if len(a) else np.nan,
                                actual=len(hit) / max(len(a), 1),
                                coverage=len(q) / n,
                                lead=np.median(lead) if len(lead) else np.nan,
                                timely=(lead >= 0.5).sum(),
                            )
                        )
                        if name == "aim" and split == "strict" and cut == 0.2 and end == 64:
                            for subset in (hit, a[~yes[a]]):
                                for i in subset[:5]:
                                    print(
                                        ids[i],
                                        ticks[i],
                                        v["j"][i],
                                        choice[i],
                                        round(p[i], 3),
                                        v["age"][i],
                                        v["time"][i],
                                        np.flatnonzero(y[i]),
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemeritcast.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
