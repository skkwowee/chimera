"""Opening and follow-up lead times for spectator review bookmarks.
Calls are selected using forecasts alone, once per round and threshold."""

import numpy as np
import pandas as pd
from crocoitezirconscore16 import FIELD, FILE, NET, OUT, PEEK, decode, development, edges, forecast, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(FIELD) as field, np.load(NET) as net, np.load(PEEK) as peek:
        s = f["s"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        tick = z["t"][s] + 32
        first = f["firstedge"]
        actual = f["nextedge"]
        ordered = actual < 50
        onset = f["lag"]
        end = f["nxt"]
        p, w = edges()
        for split in ("strict", "teams", "maps"):
            v, i, e, mass, group, make = forecast(z, f, field, net, peek, split)
            for mode in ("transfer", "full"):
                edge, second, _ = decode(v, i, e, mass, group, make(mode))
                which = second[:, :50].argmax(1)
                prob = second[:, :50].max(1)
                peak = edge.max(1)
                best = np.zeros(len(s))
                np.maximum.at(best, i, peak)
                take = np.full(len(s), len(i))
                np.minimum.at(take, i, np.where(peak == best[i], np.arange(len(i)), len(i)))
                chain = e[take]
                other = edge[take].argmax(1)
                pair = (chain == first) & (other == actual)
                for label, x, y in (
                    ("any", 1 - second[:, 50], ordered),
                    ("second", prob, which == actual),
                    ("chain", best, pair),
                ):
                    for cut in (0.2, 0.35, 0.5, 0.65) if label == "any" else (0.04, 0.08, 0.12, 0.16, 0.2):
                        j = np.flatnonzero(x >= cut)
                        if not len(j):
                            continue
                        j = j[np.lexsort((tick[j], r[j]))]
                        group0 = j[np.unique(r[j], return_index=True)[1]]
                        hit = group0[y[group0]]
                        miss = group0[~y[group0]]
                        if not len(hit):
                            continue
                        rows.append(
                            dict(
                                split=split,
                                design=mode,
                                endpoint=label,
                                cut=cut,
                                n=len(group0),
                                hits=len(hit),
                                possible=len(ids),
                                expected=x[group0].mean(),
                                observed=len(hit) / len(group0),
                                firstlead=np.median(onset[hit]),
                                lead=np.median(end[hit]),
                                early=(onset[hit] > 32).sum(),
                                other=ordered[miss].sum(),
                            )
                        )
                        if split == "strict" and mode == "full" and label == "chain" and cut == 0.08:
                            for sel in (hit[onset[hit] > 32], hit, miss[ordered[miss]], miss):
                                for j in sel[:2]:
                                    a, c = chain[j], other[j]
                                    print(
                                        d.iloc[ids[r[j]]][["demo", "round"]].tolist(),
                                        tick[j],
                                        p[a],
                                        w[a],
                                        p[c],
                                        w[c],
                                        x[j],
                                        y[j],
                                        onset[j],
                                        end[j],
                                        first[j],
                                        actual[j],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitezirconreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
