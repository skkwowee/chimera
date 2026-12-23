"""One spectator bookmark per round, including false alarms and timing."""

import numpy as np
import pandas as pd
from crocoitecoralscore16 import FILE, OUT, PLANT, ROUTE, SPEED, development, forecasts, sample


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(ROUTE) as f, np.load(PLANT) as b, np.load(SPEED) as c:
        s = f["s"]
        for file in (a, b, c):
            np.testing.assert_array_equal(s, file["s"])
        y = a["site"]
        tick = z["t"][s] + 32
        wait = f["wait"] / 64
        ids, r = np.unique(z["r"][s], return_inverse=True)
        held, active, zone = f["held"].transpose(2, 0, 1)
        early = held.any(1) & ~(held & zone).any(1) & ~active.any(1)
        for split in ("strict", "teams", "maps"):
            p, t, qs = forecasts(a, b, c, split + "_")
            for k in ("full", "solo", "attack", "still"):
                q = qs[k]
                for event, prob, valid in (("sixteen", t, f["y"][:, 2] > 0), ("plant", p, y < 2)):
                    confidence = prob * np.maximum(q, 1 - q)
                    for group, mask in (("all", s >= 0), ("early", early)):
                        for cut in (0.35, 0.5, 0.65, 0.8):
                            ix = np.flatnonzero(mask & (confidence >= cut))
                            if not len(ix):
                                continue
                            ix = ix[tick[ix].argsort(kind="stable")]
                            j = ix[np.unique(r[ix], return_index=True)[1]]
                            right = valid[j] & ((q[j] > 0.5) == y[j])
                            hit = j[right]
                            if not len(hit):
                                continue
                            rows.append(
                                dict(
                                    split=split,
                                    mode=k,
                                    event=event,
                                    group=group,
                                    cut=cut,
                                    total=len(ids),
                                    eligible=len(np.unique(r[mask])),
                                    alerts=len(j),
                                    coverage=len(j) / len(ids),
                                    forecast=confidence[j].mean(),
                                    precision=right.mean(),
                                    false_alarm=(~right).sum(),
                                    wrong_site=(valid[j] & ~right).sum(),
                                    no_event=(~valid[j]).sum(),
                                    median_lead=np.median(wait[hit]),
                                    under3=(wait[hit] < 3).sum(),
                                )
                            )
                            if (split, k, event, group, cut) == ("strict", "full", "sixteen", "early", 0.5):
                                for subset in (hit, j[~right]):
                                    if len(subset):
                                        i = subset[0]
                                        print(
                                            d.iloc[ids[r[i]]][["map", "round"]].to_dict(),
                                            tick[i],
                                            f["age"][i],
                                            confidence[i],
                                            q[i],
                                            y[i],
                                            wait[i],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitecoralreview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
