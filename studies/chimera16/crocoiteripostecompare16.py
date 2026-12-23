"""Current-vs-frozen forecasts evaluated after the same survival gate.
The Purse price table is frozen at feed time to isolate sequence changes."""

import numpy as np
import pandas as pd
from crocoitepinchmix16 import combine
from crocoitepinchpool16 import FILE as POOL
from crocoitepinchscore16 import OUT, PRIOR, decode, errors, project, score, truth, units
from crocoitepinchvalue16 import FILE as TABLE
from crocoitepinchvalue16 import price
from crocoiteriposteupdate16 import FILE, development, sample


def get(f, h):
    prefix = str(h) + "_"
    return {k[len(prefix) :]: f[k] for k in f.files if k.startswith(prefix)}


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(TABLE) as a, np.load(PRIOR) as old, np.load(POOL) as pool:
        for h in (16, 32):
            b = get(f, h)
            s = b["s"]
            ix = np.searchsorted(a["s"], s)
            np.testing.assert_array_equal(a["s"][ix], s)
            ids, r = np.unique(z["r"][s], return_inverse=True)
            k = np.searchsorted(z["hs"], h)
            v0 = z["view"][s, 3]
            vh = z["view"][s, k]
            new = (vh & ~v0).any((1, 2))
            clear = vh.any((1, 2))
            smoke = z["veil"][s, k].any((1, 2))
            alive = z["x"][s, 4, :, 5] > 0
            flash = ((z["x"][s, np.searchsorted(z["off"], h), :, 14] > 0) & alive).any(1)
            groups = units(
                dict(r=ids), r, dict(all=s >= 0, new=new, screen=~clear, clear=clear, smoke=smoke, flash=flash)
            )
            y = truth(b)
            win = a["y"][ix]
            print(h, len(s), len(ids), new.sum(), clear.sum(), smoke.sum(), flash.sum())
            for split in ("strict", "teams", "maps"):
                key = split + "_"
                pred = {k[len(key) :]: project(v.astype(float), b["feed"]) for k, v in b.items() if k.startswith(key)}
                costs = {k: errors(y, v) for k, v in pred.items()}
                score(rows, d, {"all": groups["all"]}, split, "step" + str(h), costs, list(y), "full")
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "field" + str(h),
                    {k: v[:, [0, 1, 5]] for k, v in costs.items() if k in ("full", "hold", "frozen", "silent")},
                    ["path", "edge", "trade"],
                    "full",
                )
                prior = decode(old[key + "both"][ix].astype(float))
                val = dict(prior=prior)
                local = project(pool[key + "local"][ix].astype(float), b["feed"])["path"]
                val["anchored"] = 0.5 * (prior + local)
                for k, v in pred.items():
                    val[k] = (prior + v["path"]) / 2
                    if k == "full":
                        val["start"] = combine(prior, v["path"])["halfstart"]
                        val["alone"] = v["path"]
                loss = {}
                for k, p in val.items():
                    odds = price(a[split][ix], p, a["illegal"][ix])
                    loss[k] = np.c_[
                        ((p - y["path"]) ** 2).sum(1),
                        (odds - win) ** 2,
                        -np.log(np.where(win, odds, 1 - odds).clip(1e-9)),
                    ]
                score(rows, d, {"all": groups["all"]}, split, "value" + str(h), loss, ["path", "win", "log"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteripostecompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
