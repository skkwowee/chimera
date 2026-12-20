"""First plant-anywhere spectator calls. Suppress if carrier already in a zone."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        fixed = np.load(OUT / f"plantcall-{split}-local.npz")
        ix = fixed["ix"]
        frame = dev.iloc[ix].reset_index(drop=True)
        delay = np.load(OUT / "plantregion-local.npz")["delay"][ix]
        inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
        zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -1, :5]
        outside = (inv * zone).sum(1) == 0
        keys = ["series", "demo", "round"]
        planted = frame[delay <= 20].drop_duplicates(keys).shape[0]
        scores = np.load(OUT / f"plantcompete-{split}-local.npz")
        designs = {k: scores[k][:, 1] for k in ("route", "team", "actual", "wrong")}
        designs.update(binary=scores["binary"][:, 0], regional_sum=1 - fixed["full"][:, 0])
        for model, p in designs.items():
            idx = frame[p >= 0.6].sort_values("seconds").drop_duplicates(keys).index.to_numpy()
            use = idx[outside[idx]]
            t = delay[use]
            hit = t <= 20
            rows.append(
                dict(
                    split=split,
                    model=model,
                    eligible=frame.drop_duplicates(keys).shape[0],
                    opportunities=planted,
                    calls=len(t),
                    hits=hit.sum(),
                    false_alerts=(~hit).sum(),
                    early=((t >= 5) & hit).sum(),
                    mean=p[use].mean(),
                    precision=hit.mean(),
                    median_lead=np.median(t[hit]),
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "competealert.csv", index=False)


if __name__ == "__main__":
    main()
