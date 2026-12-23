"""Compare direct access, time-factorization and deliberately wrong clocks."""

import numpy as np
import pandas as pd
from crocoitepivotscore16 import m, score, units
from crocoiterescueclock16 import FILE, development, g, layout, sample
from crocoiterescuenet16 import FILE as NEST
from crocoitewhowindow16 import FILE as WINDOW


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    keep = masks["hidden"]
    select = np.searchsorted(np.flatnonzero(keep), take)
    scopes = units(b, r, dict(all=u >= 0, t=u < 5, ct=u >= 5))
    rows = []
    with np.load(WINDOW) as f:
        lag = f["first"][take] - 16
    with np.load(FILE) as f, np.load(NEST) as truth:
        for key in ("w", "slot"):
            np.testing.assert_array_equal(f[key], truth[key])
        np.testing.assert_array_equal(f["w"][select], w[take])
        obs = truth["y"][select]
        y = obs[:, 2]
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                k.removeprefix(split + "_"): f[k][select].astype(float) for k in f.files if k.startswith(split + "_")
            }
            loss = {k: (p - y[:, None]) ** 2 for k, p in bank.items()}
            score(rows, d, scopes, split, "geometry", loss, ["direct", "factor", "ignore", "last", "reverse"], "grid")
            for mode in ("baseline", "grid"):
                p = bank[mode]
                pred = dict(
                    direct=p[:, 0],
                    factor=p[:, 1],
                    ignore=p[:, 2],
                    last=p[:, 3],
                    reverse=p[:, 4],
                    blend=p[:, :2].mean(1),
                )
                score(
                    rows,
                    d,
                    scopes,
                    split,
                    mode,
                    {k: ((v - y) ** 2)[:, None] for k, v in pred.items()},
                    ["before"],
                    "direct",
                )
                for name in ("factor", "direct", "blend"):
                    v = pred[name]
                    order = np.lexsort((u, -v, r))
                    best = order[np.unique(r[order], return_index=True)[1]]
                    for cut in (0, 0.1, 0.2, 0.3):
                        pick = best[v[best] >= cut]
                        if not len(pick):
                            continue
                        good = pick[y[pick] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope=mode,
                                design=name,
                                n=len(pick),
                                hits=len(good),
                                cut=cut,
                                forecast=v[pick].mean(),
                                aim=obs[pick, 5].sum(),
                                late=obs[pick, 3].sum(),
                                lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                            )
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuedelay.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
