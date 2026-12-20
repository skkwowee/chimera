"""Count successful warnings per eligible round, giving abstentions zero.
Contrast the original 30% damage policy with direct and factorized forecasts.
Bootstrap by series, not individual pairs. Thresholds are exploratory.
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
        n = rd.max() + 1
        assert n == 772
        group = pd.factorize(frame.series)[0][np.unique(rd, return_index=True)[1]]
        m = group.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        g = np.where(g > 0, g, 193)
        t = np.minimum(g[e, i, j], g[e, j, i])
        f = np.load(OUT / "nextfire-local.npy")[r]
        shot = np.where(f > 0, f, 193).min(1)
        start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
        for key in ("damage", "state", "forward", "factor"):
            p = z[key]
            idx = np.lexsort((j, i, -p, e))[start]
            for level in [0.3] if key == "damage" else [0.1, 0.15, 0.2, 0.25, 0.3]:
                ix = choose(rd, frame.seconds.to_numpy(), p[idx] >= level)
                ok = (t[idx[ix]] <= 192) & (shot[ix] >= 32)
                success = np.zeros(n, bool)
                success[rd[ix]] = ok
                if key == "damage":
                    assert success.sum() == 109
                    ref = success
                delta = success.astype(int) - ref
                gain = w @ np.bincount(group, delta) / (w @ np.bincount(group))
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        level=level,
                        calls=len(ix),
                        correct=ok.sum(),
                        false=len(ix) - ok.sum(),
                        added=(delta > 0).sum(),
                        lost=(delta < 0).sum(),
                        gain=delta.mean(),
                        low=np.quantile(gain, 0.025),
                        high=np.quantile(gain, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaptimepolicy.csv", index=False)
    print(df.query("level==.2 or model=='damage'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
