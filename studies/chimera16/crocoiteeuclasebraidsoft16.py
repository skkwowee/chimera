"""Fixed eight-second correction by bomb age and incumbent confidence. Weight each round equally."""

import numpy as np
import pandas as pd
from crocoiteeuclasebraiddata16 import OUT, read, store
from crocoiteeuclasebraidfit16 import data
from crocoiteeuclaseweftinfluence16 import forecasts


def main():

    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    p = read("long", store)
    g = read("grid", store)
    rows = []
    for k, _, warp in forecasts(b, src):
        shift = 0.5 * (p[k + "8side"] - g[k + "nowdirect"])
        pred = (warp + shift).clip(0, 1)
        views = {
            "all": r >= 0,
            "early": n["age"] < 640,
            "mid": (n["age"] >= 640) & (n["age"] < 1280),
            "late": n["age"] >= 1280,
            "close": abs(warp - 0.5) < 0.2,
            "far": abs(warp - 0.5) >= 0.2,
        }
        for view, mask in views.items():
            a = r[mask]
            w = 1 / np.bincount(a)[a]
            w /= w.sum()

            def mean(z, w=w, mask=mask):
                return w @ z[mask]

            for name, q in [
                ("warp", warp),
                ("update", pred),
                ("bound", np.clip(warp + shift, 0.001, 0.999)),
                ("soft", warp + np.clip(shift, -warp * 0.5, (1 - warp) * 0.5)),
                ("smooth", (warp + shift * 4 * warp * (1 - warp)).clip(0, 1)),
            ]:
                cl = q.clip(1e-5, 1 - 1e-5)
                rows.append(
                    dict(
                        split=k[:-1],
                        view=view,
                        name=name,
                        rounds=len(np.unique(a)),
                        reads=len(a),
                        brier=mean((q - y) ** 2),
                        logloss=mean(-y * np.log(cl) - (1 - y) * np.log1p(-cl)),
                        observed=mean(y),
                        predicted=mean(q),
                        mean_change=mean(abs(q - warp)),
                        clipped=mean((q == 0) | (q == 1)),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebraidsoft.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
