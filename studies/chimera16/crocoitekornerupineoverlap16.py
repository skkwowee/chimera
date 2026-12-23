"""How often does fixed-location coverage coincide with actual
access, including an alive-only comparison and order by opening."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitekornerupinehandoff16 import development, sample
from crocoitekornerupinelane16 import FILE, RAW


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(RAW) as b:
        q = a["q"]
        s = a["s"]
        np.testing.assert_array_equal(s, b["s"])
        x = b["x"][q, :, a["k"]]
        series = d.iloc[z["r"][s]].groupby("series").ngroup().to_numpy()[q]
        n = series.max() + 1
        draws = np.random.default_rng(791).multinomial(n, np.ones(n) / n, size=3000)
        for j in (1, 2, 4, 6, 8, 12, 16):
            fixed = a["frozen"][:, j]
            actual = a["actual"][:, j]
            move = a["move"][:, j]
            pivot = a["swivel"][:, j]
            alive = (x[:, j, 5] > 0) & a["alive"][:, j]
            shift = np.linalg.norm(x[:, j, :3] - x[:, 0, :3], axis=1)
            for scope, mask in dict(
                all=q >= 0,
                alive=alive,
                new=alive & ~a["frozen"][:, 0],
                far=alive & (shift >= 100),
                near=alive & (shift < 100),
            ).items():
                use = fixed & mask
                ok = use & actual
                if not use.any():
                    continue
                denom = draws @ np.bincount(series[use], minlength=n)
                num = draws @ np.bincount(series[ok], minlength=n)
                low, high = np.quantile(num[denom > 0] / denom[denom > 0], [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        tick=a["off"][j],
                        total=mask.sum(),
                        fixed=use.sum(),
                        actual=(actual & mask).sum(),
                        overlap=ok.sum(),
                        fraction=ok.sum() / use.sum(),
                        low=low,
                        high=high,
                        move=(use & move).sum(),
                        pivot=(use & pivot).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupineoverlap.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
