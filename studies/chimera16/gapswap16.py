"""Hold the call time fixed while exchanging pair rankers. Target is
damage between named players within 3s, no shot anywhere in ticks 1..31.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
        frame = d.iloc[r]
        rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        t = np.where(g > 0, g, 193)
        f = np.load(OUT / "nextfire-local.npy")[r]
        wait = np.where(f > 0, f, 193).min(1)
        hit = np.minimum(t[e, i, j], t[e, j, i]) <= 192
        success = hit & (wait[e] >= 32)
        start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
        bank = dict(np.load(OUT / f"gappool-{split}-local.npz"))
        np.testing.assert_array_equal(z["forward"], bank["forward"])
        bank["damage"] = z["damage"]
        top = {k: np.lexsort((j, i, -v, e))[start] for k, v in bank.items()}
        for policy in ("forward", "pooled", "danger", "peak"):
            calls = choose(rd, frame.seconds.to_numpy(), bank[policy][top[policy]] >= 0.2)
            group = pd.factorize(frame.series.iloc[calls])[0]
            n = group.max() + 1
            w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
            ref = top[policy][calls]
            for name, idx in top.items():
                pick = idx[calls]
                delta = success[pick].astype(int) - success[ref]
                sample = w @ np.bincount(group, delta) / (w @ np.bincount(group))
                rows.append(
                    dict(
                        split=split,
                        policy=policy,
                        ranker=name,
                        calls=len(calls),
                        changed=(pick != ref).sum(),
                        correct=success[pick].sum(),
                        late=(hit[pick] & ~success[pick]).sum(),
                        added=(delta > 0).sum(),
                        lost=(delta < 0).sum(),
                        gain=delta.mean(),
                        low=np.quantile(sample, 0.025),
                        high=np.quantile(sample, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapswap.csv", index=False)
    print(df.query("policy=='pooled'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
