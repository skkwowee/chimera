"""Repeat the 60-second CT equipment lead check at fixed times. Each cutoff selects a different cohort."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from weightbuy16 import gear


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    x = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
    lead = gear(f[:, :, 0], f[:, :, 2])[0] <= -1000
    current, even = gear(x[:, :, 5], x[:, :, 7])
    pre = x[:, 0, 13] == 0
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        fit = np.load(OUT / f"buytempo-{split}-series-local.npz")
        pred = np.clip(ref + 0.5 * (fit["opening"] - fit["pair"]), 0, 1)
        for sec in (20, 40, 50, 60, 70, 80, 90):
            for label, m in dict(
                all=lead,
                even=lead & even,
                retained=lead & even & (current <= -1000),
                lost=lead & even & (current > -1000),
                no_pistol=lead & even & ~dev["round"].isin([1, 13]).to_numpy(),
            ).items():
                q = pre & m & (dev.seconds.to_numpy() == sec)
                if not q.any():
                    continue
                z = dev[q]
                assert not z.duplicated(["series", "demo", "round"]).any()
                w = weights(z)
                y = z.win.to_numpy()
                by = pd.Series(y - ref[q]).groupby(z.series.to_numpy()).mean()
                rows.append(
                    dict(
                        split=split,
                        seconds=sec,
                        scope=label,
                        rounds=len(z),
                        series=len(by),
                        under=(by > 0).sum(),
                        wins=y.sum(),
                        t_win=w @ y,
                        clock=w @ ref[q],
                        adjusted=w @ pred[q],
                        gap=w @ (y - ref[q]),
                        omit_two=by.sort_values().iloc[:-2].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "lateparity.csv", index=False)


if __name__ == "__main__":
    main()
