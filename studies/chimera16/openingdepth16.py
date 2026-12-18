"""One retrospective first firearm event per round, including regulation pistols."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z = np.load(OUT / "hitdepth-labels-local.npz")["opening"]
    first = d.groupby(["series", "demo", "round"]).seconds.transform("idxmin").to_numpy()
    np.testing.assert_array_equal(z, z[first])
    t, i, j, hp, left, raw, group, arm, tie = z.T
    use = (first == np.arange(len(d))) & (t > 0) & (tie == 0) & (hp >= left)
    assert (i[use] // 5 != j[use] // 5).all()
    pistol = d["round"].isin([1, 13]).to_numpy()
    rows = []
    for key, mask in [("scored", first < n), ("extra", first >= n)]:
        for name, phase in [("pistol", pistol), ("other", ~pistol)]:
            for side, a in [("T", i < 5), ("CT", i >= 5)]:
                s = use & mask & phase & a
                rows.append(
                    dict(
                        group=key,
                        phase=name,
                        first=side,
                        rounds=s.sum(),
                        head=(group[s] == 1).mean(),
                        loss=(hp[s] - left[s]).mean(),
                        lethal=(left[s] == 0).mean(),
                        armor=(arm[s] > 0).mean(),
                        t_win=d.win.to_numpy()[s].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "openingdepth.csv", index=False)


if __name__ == "__main__":
    main()
