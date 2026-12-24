"""How much observed exposure needs both poses? Recheck after sustained contact."""

import numpy as np
import pandas as pd
from crocoiteeuclasebatistefit16 import OUT, bob, data, read, store


def main():
    _, d, *_ = data()
    o, t = [read(k, bob) for k in ["data", "task"]]
    p, z = [read(k, store) for k in ["fine", "edge"]]
    m = t["ally"]
    i = t["i"][m]
    r = o["r"][i]
    rows = []
    for width in [1, 4, 8, 16]:
        for horizon in [32, 48]:
            open_path = p["live"] & p["actual"]
            flag = np.lib.stride_tricks.sliding_window_view(open_path, width, axis=1).all(-1)
            dt = np.where(flag.any(1), flag.argmax(1) + 1, 9999)
            if width == 1:
                np.testing.assert_array_equal(dt, z["dt"])
            if width == 4:
                np.testing.assert_array_equal(dt, z["sustain"])
            ids = np.flatnonzero(o["core"][i] & ~p["same"][:, 0] & (dt <= horizon))
            for offset in sorted({0, width - 1}):
                h = dt[ids] - 1 + offset
                code = p["fixed"][ids, h].astype(int) + 2 * p["react"][ids, h]
                series, group = np.unique(d.series.to_numpy()[r[ids]], return_inverse=True)
                rng = np.random.default_rng(871)
                w = rng.multinomial(len(series), np.ones(len(series)) / len(series), size=2500)
                for key, name in enumerate(["joint", "personal", "shooter", "either"]):
                    member = code == key
                    q = ids[member]
                    lo, hi = np.quantile(w @ np.bincount(group, member) / (w @ np.bincount(group)), [0.025, 0.975])
                    rows.append(
                        dict(
                            width=width,
                            horizon=horizon,
                            offset=offset,
                            category=name,
                            n=len(q),
                            total=len(ids),
                            share=member.mean(),
                            low=lo,
                            high=hi,
                            returns=sum(t["reply"][m][q] <= 96),
                            deaths=sum(t["death"][m][q] <= 96),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebatistejoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
