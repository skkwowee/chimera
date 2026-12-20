"""Spectator only. Rank players outside estimated enemy view for near-term gun damage."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from replaydesk16 import player


def main(repaired=False):
    source = "pacedangerprior" if repaired else "pacedanger"
    report = "dangercastprior" if repaired else "dangercast"
    dev = load_forecasts()[0]
    sight = np.load(OUT / "pastview-local.npz")["possible"][: len(dev), -1]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"{source}-{split}-local.npz")
        r, j = cache["r"], cache["j"]
        hidden = ~(sight[r, :, j] & (np.arange(10) // 5 != j[:, None] // 5)).any(1)
        f = dev.iloc[r].reset_index(drop=True)
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        sec = f.seconds.to_numpy()
        ranks = {}
        for model in ("move", "reverse", "path", "pace"):
            p = cache["hidden_" + model][:, 0]
            order = np.lexsort((j, -p, sec, rd))
            ranked = order[hidden[order]]
            ranks[model] = ranked[np.sort(np.unique(r[ranked], return_index=True)[1])]
        for model, rank in ranks.items():
            for threshold in (0.2, 0.3, 0.4):
                p = cache["hidden_" + model][:, 0]
                high = rank[p[rank] >= threshold]
                call = high[np.unique(rd[high], return_index=True)[1]]
                if split == "maps" and model == "path" and threshold == 0.3:
                    local = f.iloc[call][["series", "demo", "round", "seconds", "map"]].copy()
                    local["audience"] = "spectator"
                    local["slot"] = [player(k) for k in j[call]]
                    local["text"] = [
                        f"Watch {slot} here. They could take fire in the next second." for slot in local.slot
                    ]
                    local.to_csv(OUT / f"{report}-local.csv", index=False)

                def ticks(idx, r=r, j=j):
                    t = gun[r[idx], :, j[idx], 0]
                    return np.where(t > 0, t, 999).min(1)

                lead = ticks(call)
                hit = lead <= 64
                baseline = pd.Series(ranks["move"], index=r[ranks["move"]]).loc[r[call]].to_numpy()
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        threshold=threshold,
                        rounds=len(np.unique(rd)),
                        calls=len(call),
                        hits=hit.sum(),
                        false_alarms=(~hit).sum(),
                        early=(hit & (lead >= 32)).sum(),
                        median_lead=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                        precision=hit.mean() if len(call) else np.nan,
                        mean=p[call].mean() if len(call) else np.nan,
                        move_same_time=(ticks(baseline) <= 64).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{report}.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
