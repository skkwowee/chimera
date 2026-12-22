"""Selenite. Score implied ten-player casualties and priced win.

Compare a marginal death penalty with linked likelihood alone.
Score identical +32 clocks and refit prices within each split,
including exclusion of all series appearing on the held map.
"""

import numpy as np
import pandas as pd
from jasperprice16 import bootstrap, joint, read
from malachitebank16 import development, load
from malachiteprice16 import price
from rhenitebank16 import load as earlier
from selenitegear16 import transfer
from selenitenet16 import MAIN, OUT, SPLITS, TEST, path


def loss(z, p, roll, truth):
    q, r, pr = joint(z, p)
    live = z["ten_live"]
    idx = np.arange(10)
    other = live & (idx != z["v"][:, None]) & (idx != z["ten_k"][:, None])
    e = (r - z["ten_y"][:, :, 2]) ** 2
    return dict(
        counts=((q - truth) ** 2).sum(1),
        exact=-np.log(pr.clip(1e-12)),
        death=(e * live).sum(1) / live.sum(1),
        pair=(e * (live & ~other)).sum(1) / 2,
        other=(e * other).sum(1) / other.sum(1).clip(1),
        win=((q * roll).sum(1) - z["win"]) ** 2,
        first=(
            (p[:, :, :11].mean(0) - np.eye(11)[np.where(z["ten_death"].min(1) < 999, z["ten_death"].argmin(1), 10)])
            ** 2
        ).sum(1),
    )


def main():
    z = load()
    a = transfer(earlier())
    idx = a["age"] == 32
    for k in ("r", "tick", "v"):
        np.testing.assert_array_equal(z[k], a[k][idx])
    for k in ("train_maps_series", "test_maps_series"):
        z[k] = a[k][:, idx]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    stat = bootstrap(development()[0], z["r"])
    rows = []
    for s in SPLITS:
        truth, roll, bank = price(z, s, z["ten_y"].astype(float), ally, 32)
        preds = {k: read(z, path(s, k)) for k in MAIN + (TEST if s == "strict" else ())}
        scores = {k: loss(z, p, roll, truth) for k, p in preds.items() if k != "direct"}
        scores["direct"] = dict(win=(preds["direct"][:, :, -1].mean(0) - z["win"]) ** 2)
        scores.update({k: dict(win=(p - z["win"]) ** 2) for k, p in bank.items()})
        for k, d in scores.items():
            for ref in ["marginal", "pool"] if k in ("direct", "stock", "pooled", "single") else ["marginal"]:
                if k == ref:
                    continue
                for key, v in d.items():
                    score = scores[ref][key]
                    rows.append(
                        dict(
                            split=s,
                            task=key,
                            model=ref,
                            ref=k,
                            n=len(v),
                            base=v.mean(),
                            score=score.mean(),
                            **stat(v - score),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "seleniteprice.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
