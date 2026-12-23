"""Carminite. Where does modeling shared danger change a forecast?
Pick the largest upward or downward change across living players
per development decision. First threshold crossing per round.
Selection on the forecast difference can magnify miscalibration.
"""

import numpy as np
import pandas as pd
from adamitenet16 import k
from carminitehelp16 import FILE
from carminitescore16 import OLD, development, forecasts, g, m, read, risk, truth
from johannseniteaudit16 import slot
from johannsenitenet16 import forward
from seranditescore16 import e


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    lag = forward(k.events(), at, "take")
    y = truth(z)
    np.testing.assert_array_equal((lag <= 64) & z["live"], y[:, :, 0])
    rows = []
    with np.load(OLD) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            r = risk(f, split, z)
            base = forecasts(bank[split + "_base"].astype(float), r)[:, :, 0]
            for name in ("shared", "cover", "wrong"):
                p = forecasts(bank[split + "_" + name].astype(float), r)[:, :, 0]
                for sign in (1, -1):
                    diff = np.where(z["live"], sign * (p - base), -1)
                    top = diff.max(1)
                    who = diff.argmax(1)
                    for cut in (0.025, 0.05, 0.1, 0.15):
                        j = e.first_crossing(z, top, cut)
                        if len(j) < 5:
                            continue
                        h = who[j]
                        pos = lag[j, h] <= 64
                        times = lag[j[pos], h[pos]]
                        rows.append(
                            dict(
                                split=split,
                                design=name,
                                sign=sign,
                                cut=cut,
                                n=len(j),
                                hits=pos.sum(),
                                false=(~pos).sum(),
                                base=base[j, h].mean(),
                                forecast=p[j, h].mean(),
                                observed=pos.mean(),
                                median_s=np.median(times) / 64 if len(times) else np.nan,
                                quarter=(times >= 16).sum(),
                                survive=y[j, h, 1].sum(),
                            )
                        )
                        if split == "strict" and name == "shared" and cut == 0.1:
                            for a in list(j[pos][:1]) + list(j[~pos][:1]):
                                v = meta.iloc[a]
                                print(
                                    sign,
                                    v["pair"],
                                    v["map"],
                                    v["round"],
                                    z["t"][a],
                                    slot(z["u"][a]),
                                    slot(who[a]),
                                    base[a, who[a]],
                                    p[a, who[a]],
                                    lag[a, who[a]],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "carminiteshift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
