"""Score proxy opportunities and actual counterfire as distinct endpoints."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import responses
from crocoitepivotscore16 import m, score, units
from crocoiterescuehit16 import FILE, development, g, layout, sample


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    select = np.searchsorted(np.flatnonzero(masks["hidden"]), take)
    hit, _, _, trade, death = responses(z, b, r, u)
    rows = []
    scopes = units(b, r, dict(all=u >= 0, t=u < 5, ct=u >= 5))
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["w"][select], w[take])
        np.testing.assert_array_equal(f["slot"][select], u)
        y = f["truth"][select]
        np.testing.assert_array_equal(y[:, 1], (hit <= 80) & (hit < death))
        np.testing.assert_array_equal(y[:, 5], trade)
        print(y.sum(0))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                k.removeprefix(split + "_"): f[k][select].astype(float) for k in f.files if k.startswith(split + "_")
            }
            direct = bank.pop("direct")
            loss = {k: (v - y) ** 2 for k, v in bank.items()}
            score(rows, d, scopes, split, "proxy", loss, ["union", "live", "early", "before", "line", "trade"], "full")
            score(
                rows,
                d,
                scopes,
                split,
                "direct",
                dict(full=loss["full"][:, 1:2], direct=(direct - y[:, 1:2]) ** 2),
                ["live"],
                "full",
            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescueunion.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
