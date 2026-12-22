"""Rhenite. Score pooled spectator forecasts at the identical +32 clocks.

Use Malachite count prices to isolate the effect of transferring
linked hazards. The earlier decisions can be from the same training
round. Never fit on earlier rows of a held demo. All paired intervals
resample series with fitted models fixed. Other eight excludes the
two original participants and scores only living players.
"""

import numpy as np
import pandas as pd
from jasperprice16 import bootstrap, counts, joint, read
from malachitebank16 import development, load
from peridotlean16 import path as prior
from rhenitenet16 import MAIN, OUT, SPLITS, TEST, path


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
    truth = counts(z["ten_live"], z["ten_y"][:, :, 2].astype(float), z["side"])
    stat = bootstrap(development()[0], z["r"])
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"malachiteprice-{s}-local.npz") as f:
            for k in ("r", "tick", "v"):
                np.testing.assert_array_equal(z[k], f[k])
            roll = f["roll"]
        preds = {k: read(z, path(s, k)) for k in MAIN + (TEST if s == "strict" else ())}
        preds["lean"] = read(z, prior(s, "lean"))
        preds["blend"] = np.concatenate([preds["lean"][:, :, :111], preds["pool"][:, :, :111]], 0)
        scores = {k: loss(z, p, roll, truth) for k, p in preds.items() if k != "direct"}
        scores["direct"] = dict(win=(preds["direct"][:, :, -1].mean(0) - z["win"]) ** 2)
        for k, d in scores.items():
            for ref in ["pool", "blend"] if k in ("lean", "single") else ["pool"]:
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
    df.to_csv(OUT / "rheniteprice.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and task=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
