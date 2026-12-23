"""Carminite. Spectator-only review opportunities for teammates.
Take the highest one-second injury probability among other live
teammates at each miss. First crossing per round and cut per design.
Lead measured to the first future recorded opposing gun damage.
"""

import numpy as np
import pandas as pd
from adamitenet16 import k
from carminitecross16 import FILE
from carminitescore16 import OLD, development, forecasts, g, m, read, risk, truth
from johannseniteaudit16 import slot
from johannsenitenet16 import forward
from seranditescore16 import e


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    c = k.events()
    lag = forward(c, at, "take")
    y = truth(z)
    np.testing.assert_array_equal((lag <= 64) & z["live"], y[:, :, 0])
    team = (np.arange(10) // 5 == z["u"][:, None] // 5) & (np.arange(10) != z["u"][:, None]) & z["live"]
    quiet = np.searchsorted(c["take"], at, "right") == np.searchsorted(c["take"], at - 32)
    rows = []
    with np.load(OLD) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            death = risk(f, split, z)
            for name in ("base", "full", "wrong", "direct"):
                q = bank[split + "_" + ("full" if name == "direct" else name)]
                p = q[:, :, 0] if name == "direct" else forecasts(q, death)[:, :, 0]
                for scope, mask in (("team", team), ("quiet", team & quiet)):
                    score = np.where(mask, p, -1)
                    top = score.max(1)
                    who = score.argmax(1)
                    for cut in (0.25, 0.5, 0.75):
                        j = e.first_crossing(z, top, cut)
                        if not len(j):
                            continue
                        h = who[j]
                        pos = lag[j, h] <= 64
                        times = lag[j[pos], h[pos]]
                        rows.append(
                            dict(
                                split=split,
                                design=name,
                                scope=scope,
                                cut=cut,
                                n=len(j),
                                eligible=len(np.unique(z["r"][top >= 0])),
                                hits=pos.sum(),
                                false=(~pos).sum(),
                                forecast=top[j].mean(),
                                observed=pos.mean(),
                                median_s=np.median(times) / 64 if len(times) else np.nan,
                                quarter=(times >= 16).sum(),
                                survive=y[j, h, 1].sum(),
                                round_wins=z["win"][j].sum(),
                            )
                        )
                        if split == "strict" and scope == "quiet" and name == "full" and cut == 0.5:
                            for a in list(j[pos][times >= 16][:2]) + list(j[~pos][:2]):
                                r = meta.iloc[a]
                                print(
                                    r["pair"],
                                    r["map"],
                                    r["round"],
                                    z["t"][a],
                                    slot(z["u"][a]),
                                    slot(who[a]),
                                    top[a],
                                    lag[a, who[a]],
                                    y[a, who[a]],
                                    z["win"][a],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "carminitealert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
