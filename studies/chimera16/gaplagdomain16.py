"""Descriptive opening associations in both development pools.
Hold fitted control regressions fixed in the series bootstrap.
"""

import numpy as np
import pandas as pd
from gaprefit16 import design
from history16 import OUT


def main():
    d, n, r, _, age, state, bank = design()
    rows = []
    for pool, m in dict(scored=r < n, extra=r >= n).items():
        use = m & (age == 0)
        frame = d.iloc[r[use]]
        y = frame.win.to_numpy()
        group = pd.factorize(frame.series)[0]
        k = group.max() + 1
        w = np.random.default_rng(16).multinomial(k, np.ones(k) / k, size=5000)
        for name in ("actual", "lag1", "yaw_mean", "smoothed"):
            for mode, c in dict(map=pd.get_dummies(frame["map"]).to_numpy(), state=state[use]).items():
                a = np.c_[np.ones(len(y)), c].astype(float)
                a /= np.linalg.norm(a, axis=0).clip(min=1)
                v = np.c_[bank[name][use], y]
                x, b = (v - a @ np.linalg.lstsq(a, v, rcond=None)[0]).T
                x /= x.std()
                num = np.bincount(group, x * b)
                den = np.bincount(group, x * x)
                draw = w @ num / (w @ den)
                rows.append(
                    dict(
                        pool=pool,
                        model=name,
                        control=mode,
                        n=len(x),
                        slope=num.sum() / den.sum(),
                        low=np.quantile(draw, 0.025),
                        high=np.quantile(draw, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaplagdomain.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
