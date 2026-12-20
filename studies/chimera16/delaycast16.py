"""Same-frame ranking controls at first delayed spectator warning."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval
from replaydesk16 import player


def main(repaired=False):
    tag = "prior" if repaired else ""
    dev = load_forecasts()[0]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"delayrisk{tag}-{split}-local.npz")
        r, j = data["r"], data["j"]
        f = dev.iloc[r].reset_index(drop=True)
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        p = data["long"][:, 2]
        order = np.lexsort((j, -p, f.seconds.to_numpy(), rd))
        high = order[p[order] >= 0.2]
        first = high[np.unique(rd[high], return_index=True)[1]]
        if split == "maps":
            local = f.iloc[first][["series", "demo", "round", "seconds", "map"]].copy()
            local["slot"] = [player(k) for k in j[first]]
            local["audience"] = "spectator"
            local["text"] = [f"Keep an eye on {s}. They could take a hit in the next two seconds." for s in local.slot]
            local.to_csv(OUT / f"delaycast{tag}-local.csv", index=False)
        scores = {key: data[key][:, 2] for key in ("move", "short", "long", "reverse")}
        scores["any"] = 1 - data["long"][:, 0]
        hits = gun[r, :, j, 0]
        ticks = np.where(hits > 0, hits, 999).min(1)
        y = (ticks >= 32) & (ticks <= 128)
        observed = f.iloc[first].reset_index(drop=True)
        for key, score in scores.items():
            idx = np.lexsort((j, -score, r))
            unique, loc = np.unique(r[idx], return_index=True)
            choice = idx[loc[np.searchsorted(unique, r[first])]]
            np.testing.assert_array_equal(r[choice], r[first])
            if key == "long":
                np.testing.assert_array_equal(choice, first)
            gain = y[first].astype(float) - y[choice]
            rows.append(
                dict(
                    split=split,
                    control=key,
                    calls=len(first),
                    different=(first != choice).sum(),
                    long_hits=y[first].sum(),
                    control_hits=y[choice].sum(),
                    long_only=(gain > 0).sum(),
                    control_only=(gain < 0).sum(),
                    **interval(observed, np.ones(len(first)) / len(first), gain),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"delaycast{tag}.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
