"""How often do two observed damage sources both have alternative visible targets?"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, load_forecasts


def main():
    n = len(load_forecasts()[0])
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -8:] > 0
    ids = np.arange(10)
    rows = []
    for f in (0, 1):
        z = hit[:, :, 5 * f : 5 * f + 5]
        r, t = np.where((z.any(3).sum(2) == 2) & (z.sum((2, 3)) == 2))
        src, b = np.where(z[r, t].reshape(-1, 10))
        src = src % 5
        src = src.reshape(-1, 2) + 5 * f
        b = b.reshape(-1, 2)
        for name, seen in (("start", view[:, :-1]), ("either", view[:, :-1] | view[:, 1:])):
            v = seen[r[:, None], t[:, None], src] & (ids // 5 != f)
            ok = np.take_along_axis(v, b[..., None], 2).all((1, 2))
            count = v.sum(2)
            shared = b[:, 0] == b[:, 1]
            chance = (v[:, 0] & v[:, 1]).sum(1) / count.prod(1).clip(min=1)
            for key, m in (
                ("all", r >= 0),
                ("feasible", ok),
                ("one_choice", ok & (count > 1).any(1)),
                ("both_choice", ok & (count > 1).all(1)),
            ):
                rows.append(
                    dict(
                        side=["T", "CT"][f],
                        frame=name,
                        group=key,
                        events=m.sum(),
                        windows=np.unique(r[m]).size,
                        shared=shared[m].sum(),
                        uniform_expected=chance[m].sum() if key != "all" else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "focuschoice.csv", index=False)


if __name__ == "__main__":
    main()
