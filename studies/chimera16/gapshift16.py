"""Exploratory fixed corrections after seeing development residual associations.
No fitted coefficients. Test concentration by dropping top 1% absolute shifts
and their entire rounds. Report full-population gains with excluded rows unchanged.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def main():
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    post = development()[1][: len(dev), -1, 0, 13] > 0
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        for key, ctrl in [("forward", "state"), ("reverse", "state"), ("forward", "reverse")]:
            delta = z[key] - z[ctrl]
            shift = delta[:, 0] - delta[:, 1]
            largest = np.argsort(-abs(shift), kind="stable")[: int(np.ceil(0.01 * len(r)))]
            rest = ~np.isin(rd[r], rd[r[largest]])
            for scale in [0.05, 0.1, 0.2]:
                for scope, mask in dict(all=r >= 0, pre=~post[r], post=post[r], other_rounds=rest).items():
                    a = r[mask]
                    p = ref.astype(float).copy()
                    p[a] = (p[a] + scale * shift[mask]).clip(0, 1)
                    gain = (ref.astype(float) - y) ** 2 - (p - y) ** 2
                    rows.append(
                        dict(
                            split=split,
                            model=key,
                            control=ctrl,
                            scale=scale,
                            scope=scope,
                            windows=len(a),
                            rounds=len(np.unique(rd[a])),
                            brier=w @ ((p - y) ** 2),
                            **interval(dev, w, gain),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapshift.csv", index=False)
    print(
        out.query("scale==.1 and (scope=='all' or (model=='forward' and control=='state'))")
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
