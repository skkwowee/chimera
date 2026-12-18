"""Check opening gear transfer by round and separate nested forecast shifts."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = d.win.to_numpy()
    first = d.groupby(["series", "demo", "round"]).seconds.transform("idxmin").to_numpy() == np.arange(len(d))
    row = np.arange(len(d))
    r = d["round"].to_numpy()
    gear = np.load(OUT / "freezebuy-local.npy")[:, 0, :, 2].reshape(len(d), 2, 5).mean(2)
    rich = gear.min(1) >= 4000
    pistol = np.isin(r, [1, 13])
    rows = []
    for key, mask in [("scored", row < n), ("extra", row >= n)]:
        for label, flag in dict(
            pistol=pistol,
            first=r == 1,
            second=r == 13,
            rich_first=rich & (r <= 12),
            rich_second=rich & (r > 12) & (r <= 24),
            poor_other=~pistol & (gear.min(1) < 1500),
        ).items():
            ix = first & mask & flag
            f = d.iloc[np.flatnonzero(ix)]
            rows.append(
                dict(
                    group=key,
                    label=label,
                    rounds=len(f),
                    series=f.series.nunique(),
                    t_wins=y[ix].sum(),
                    win_rate=y[ix].mean(),
                    series_mean=f.groupby("series").win.mean().mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "freezeaudit.csv", index=False)
    w = weights(dev)
    records = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"freezescore-{split}-local.npz")
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        for ctrl in ("state", "both"):
            for model in ("freeze_weapons", "later_weapons"):
                for ref in ("clock", "combined"):
                    z = patch[ref]
                    p = (z + 0.5 * (raw[model] - raw[ctrl])).clip(0, 1)
                    loss = (p - y[:n]) ** 2
                    gain = (z - y[:n]) ** 2 - loss
                    records.append(
                        dict(
                            split=split,
                            control=ctrl,
                            model=model,
                            reference=ref,
                            brier=w @ loss,
                            ece=score(p, y[:n], w)["ece"],
                            pistol=w @ (gain * pistol[:n]),
                            **interval(dev, w, gain),
                        )
                    )
    pd.DataFrame(records).to_csv(OUT / "freezemix.csv", index=False)


if __name__ == "__main__":
    main()
