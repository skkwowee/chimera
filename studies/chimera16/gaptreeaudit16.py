"""Compare pair probabilities on identical windows and identical pairs.
Use the logistic and tree first crossings separately to detect selection effects.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        old, new = [dict(np.load(OUT / f"{name}-{split}-local.npz")) for name in ("gapdual", "gaptree")]
        for key in ("r", "e", "i", "j"):
            np.testing.assert_array_equal(old[key], new[key])
        r, e, i, j = [old[k] for k in ("r", "e", "i", "j")]
        g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        t = np.where(g > 0, g, 193)
        hit = np.minimum(t[e, i, j], t[e, j, i]) <= 192
        frame = d.iloc[r]
        rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        series = pd.factorize(frame.series)[0]
        n = series.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
        for feature in ("state", "forward", "reverse"):
            p, q = old[feature], new[feature]
            sets = dict(all=np.arange(len(e)))
            for key, z in (("logistic", p), ("trees", q)):
                idx = np.lexsort((j, i, -z, e))[start]
                assert np.array_equal(e[idx], np.arange(len(r)))
                calls = choose(rd, frame.seconds.to_numpy(), z[idx] >= 0.3)
                sets[key] = idx[calls]
            for policy, ix in sets.items():
                diff = (p[ix] - hit[ix]) ** 2 - (q[ix] - hit[ix]) ** 2
                group = series[e[ix]]
                gain = w @ np.bincount(group, diff, minlength=n) / (w @ np.bincount(group, minlength=n))
                rows.append(
                    dict(
                        split=split,
                        feature=feature,
                        policy=policy,
                        n=len(ix),
                        rate=hit[ix].mean(),
                        logistic=p[ix].mean(),
                        trees=q[ix].mean(),
                        logistic_brier=((p[ix] - hit[ix]) ** 2).mean(),
                        tree_brier=((q[ix] - hit[ix]) ** 2).mean(),
                        gain=diff.mean(),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaptreeaudit.csv", index=False)
    print(df.query("feature=='forward'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
