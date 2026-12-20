"""First outside-zone feed calls at 0.60 across all eligible development rounds.
Payoffs are illustrative, not measured viewer preferences. A correct call
with >=5 seconds lead earns one. A late hit or abstention earns zero.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval


def main():
    d = load_forecasts()[0]
    label = np.load(OUT / "plantregion-local.npz")
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[: len(d), -1, :5]
    bomb = np.load(OUT / "inventory-local.npy", mmap_mode="r")[: len(d), -1, :5, 0]
    outside = ~((zone > 0) & (bomb > 0)).any(1)
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"plantcall-{split}-local.npz")
        ix = cache["ix"]
        delay = label["delay"][ix]
        truth = np.where((delay > 0) & (delay <= 20), 1 + (label["region"][ix] != cache["order"][:, 0]).astype(int), 0)
        f = d.iloc[ix].reset_index(drop=True)
        group = f.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
        frame = f[~pd.Series(group).duplicated()]
        assert len(frame) == 518
        w = np.full(len(frame), 1 / len(frame))
        values = {}
        for name in ("full", "carrier", "state", "team", "static", "carrier_move"):
            p = cache[name] if name in cache else np.load(OUT / f"plantmotion-{split}-local.npz")[name]
            ids = np.flatnonzero(p[:, 1:].max(1) >= 0.6)
            ids = ids[np.argsort(f.seconds.to_numpy()[ids])]
            first = ids[np.unique(group[ids], return_index=True)[1]]
            calls = first[outside[ix[first]]]
            correct = (p[calls, 1:].argmax(1) + 1) == truth[calls]
            early = correct & (delay[calls] >= 5)
            for cost in (0, 0.5, 1, 2):
                value = np.zeros(len(frame))
                value[group[calls]] = early.astype(float) - cost * (~correct)
                if name == "full":
                    values[cost] = value
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        cost=cost,
                        calls=len(calls),
                        early=early.sum(),
                        miss=(~correct).sum(),
                        points=value.sum(),
                        **interval(frame, w, values[cost] - value),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantutility.csv", index=False)
    print(out[out.cost == 1].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
