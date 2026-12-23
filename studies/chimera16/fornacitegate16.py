"""Fornacite. Can an earlier-injury gate improve usable lead?
Approximate early risk by subtracting delayed from total injury
probability. These are separate models. Record inconsistent forecasts
and only use the nonnegative difference for the gate. Measurements
on each design's own selected first crossing, without future filters.
"""

import numpy as np
import pandas as pd
from adamitenet16 import k
from carminitescore16 import development, g, m, read
from fornacitelate16 import FILE
from fornacitenet16 import FILE as ANY
from johannsenitenet16 import forward
from seranditescore16 import e


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    lag = forward(k.events(), at, "take")
    live = z["live"]
    rows = []
    with np.load(ANY) as f:
        for key in ("r", "u", "t"):
            np.testing.assert_array_equal(z[key], f[key])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            later = bank[split + "_full"].astype(float)
            total = f[split + "_base"].astype(float)
            early = (total - later).clip(0, 1)
            for gate in (1.0, 0.25, 0.15, 0.1):
                for cut in (0.2, 0.25, 0.3, 0.35):
                    score = np.where(live & (early <= gate), later, -1)
                    who = score.argmax(1)
                    j = e.first_crossing(z, score.max(1), cut)
                    if not len(j):
                        continue
                    h = who[j]
                    t = lag[j, h]
                    hit = (t > 16) & (t <= 64)
                    rows.append(
                        dict(
                            split=split,
                            gate=gate,
                            cut=cut,
                            n=len(j),
                            eligible=len(np.unique(z["r"])),
                            hits=hit.sum(),
                            false=(~hit).sum(),
                            early=(t <= 16).sum(),
                            forecast=later[j, h].mean(),
                            rate=hit.mean(),
                            early_forecast=early[j, h].mean(),
                            inconsistent=(later[j, h] > total[j, h]).sum(),
                            median_s=np.median(t[hit]) / 64 if hit.any() else np.nan,
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "fornacitegate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
