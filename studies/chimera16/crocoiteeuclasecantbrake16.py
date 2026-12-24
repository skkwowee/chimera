"""Retrospective event-matched speed changes. Use strict pre-event poses and match impact to shooter."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasecant" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()

    rows = []

    e = read("events", flint)
    s = read("pose", flint)
    ray = read("ray", flint)
    x = s["pose"]
    r = s["r"]

    def speed(idx, t, start, end):
        diff = x[idx, t - end, 0, 2:4] - x[idx, t - start, 0, 2:4]
        return np.linalg.norm(diff, axis=1) * 64 / (start - end)

    for name, delay in [
        ("fire", e["fire"]),
        ("hit", e["hit"]),
        ("open", e["exposure"]),
        ("fixed", np.full(len(x), 17)),
    ]:
        for window in [0, 8, 16]:
            t = delay - 1 - window
            valid = (t >= 16) & (delay <= 128)
            ix = np.flatnonzero(valid)
            ix = ix[ray["live"][ix, t[ix]] & ray["live"][ix, delay[ix] - 1]]
            if not len(ix):
                continue
            v1 = speed(ix, t[ix], 16, 8)
            v2 = speed(ix, t[ix], 4, 0)
            key = np.c_[r[ix], s["tick"][ix] + delay[ix], s["j"][ix]]
            order = np.argsort(s["tick"][ix], kind="stable")
            first = order[np.unique(key[order], axis=0, return_index=True)[1]]
            for mode, idx in [("pairs", np.arange(len(ix))), ("actor", first)]:
                for cut in [35, 45, 60]:
                    brake = (v1[idx] > 100) & (v2[idx] < cut)
                    hold = (v1[idx] < cut) & (v2[idx] < cut)
                    move = (v1[idx] > 100) & (v2[idx] > 100)
                    rows.append(
                        dict(
                            event=name,
                            window=window,
                            scope=mode,
                            threshold=cut,
                            n=len(idx),
                            rounds=len(np.unique(r[ix[idx]])),
                            moving=(v1[idx] > 100).sum(),
                            brake=brake.sum(),
                            hold=hold.sum(),
                            continued=move.sum(),
                            fraction=brake.mean(),
                            medianBefore=np.median(v1[idx]),
                            medianNow=np.median(v2[idx]),
                        )
                    )
                    if mode == "actor" and cut == 45 and name == "hit" and window == 0:
                        for a0 in [brake, hold, move]:
                            for u in idx[a0][:2]:
                                z = ix[u]
                                print(
                                    r[z],
                                    s["tick"][z],
                                    s["j"][z],
                                    s["h"][z],
                                    round(v1[u]),
                                    round(v2[u]),
                                    e["exposure"][z],
                                    e["fire"][z],
                                    e["hit"][z],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecantbrake.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
