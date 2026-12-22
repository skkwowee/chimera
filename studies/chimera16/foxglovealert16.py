"""Foxglove. First mortality warnings during the follow-up.

Strict development. At +32 while the round continues, count the
earliest call above cutoff in each round. Name the highest risk living
player in each scope. Compare outcomes with the available kill-time
estimate for the same player on this selected panel, not as a fair
head-to-head. Death by tick +128 can be any cause. Trade counts only
a called killer whose next opposing gun kill or death from the original
pause is death after +32. Keep call rates distinct from round outcomes.
Intervals resample series with predictions fixed. Spectator only.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from foxglovescore16 import OUT, bootstrap, development, load, read
from tarndeck16 import role


def main():
    z, v = load()
    d = development()[0]
    i, p = read(z, "strict", "chain")
    with np.load(OUT / "foxgloveprice-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        score = f["death"][i]
        keep = f["keep"][i]
        t = f["hazard"][i]
    live = (v["action"][i] < 15) & keep[:, None]
    assert np.array_equal(score > 0, live)
    hero = np.arange(10) == z["i"][i, None]
    row = np.arange(len(i))
    r = z["r"][i]
    rows = []
    masks = dict(
        any=live,
        killer=live & hero,
        other=live & ~hero,
        brake=live & ~hero & v["drive"][i] & (v["move"][i] == 0) & (z["past"][i, 2, :, 5] > 0),
    )
    for scope, mask in masks.items():
        src = (score * mask).argmax(1)
        best = score[row, src]
        delay = v["death"][i, src] - 32
        hit = delay <= 96
        own = hero[row, src]
        trade = own & (z["helper"][i] >= 0) & z["trade"][i] & (z["when"][i] > 32) & (z["when"][i] <= 128)
        assert (hit[trade]).all()
        side = np.where(src < 5, t, 1 - t)
        won = z["frame"].win.to_numpy()[i] == (src < 5)
        base = p["state"][row, src, 4:].sum(1)
        for cut in (0.20, 0.35, 0.50):
            ids = row[mask.any(1) & (best >= cut)]
            if len(ids) < 10:
                continue
            k = ids[first(r[ids], z["tick"][i[ids]], best[ids])]
            if len(k) < 10:
                continue
            s = k[hit[k]]
            f = k[~hit[k]]
            if not len(s) or not len(f):
                continue
            low = bootstrap(d, r[k])(hit[k].astype(float))
            rows.append(
                dict(
                    scope=scope,
                    cut=cut,
                    eligible=len(np.unique(r[mask.any(1)])),
                    calls=len(k),
                    hits=len(s),
                    false=len(f),
                    rate=len(s) / len(k),
                    low=low["low"],
                    high=low["high"],
                    mean=best[k].mean(),
                    brier=np.square(hit[k] - best[k]).mean(),
                    prior=base[k].mean(),
                    median=np.median(delay[s]) / 64,
                    one=(delay[s] >= 64).sum(),
                    trades=trade[k].sum(),
                    won=won[k].mean(),
                    price=side[k].mean(),
                    hit_win=won[s].mean(),
                    hit_price=side[s].mean(),
                    miss_win=won[f].mean(),
                    miss_price=side[f].mean(),
                )
            )
            if cut == 0.35:
                for group in [s, f]:
                    b = group[best[group].argmax()]
                    j = i[b]
                    entry = d.iloc[r[b]]
                    print(
                        scope,
                        entry.pair,
                        entry["map"],
                        entry["round"],
                        round(z["seconds"][j] + 0.5, 3),
                        role(src[b]),
                        best[b],
                        hit[b],
                        delay[b],
                        trade[b],
                        won[b],
                        side[b],
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "foxglovealert.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
