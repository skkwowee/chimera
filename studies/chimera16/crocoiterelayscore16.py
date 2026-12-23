"""Competing first hit and trade scores. Independent heads yield a
minimum-time distribution via products of cumulative miss probabilities.
"""

import numpy as np
import pandas as pd
from crocoitepulsepath16 import FILE as OLD
from crocoitepulsescore16 import e, m, setup, timing
from crocoiterelaynet16 import FILE, development, g, sample, truth


def summary(p, ind):
    if ind:
        miss = (1 - p[:, :, :4].cumsum(2)).clip(0, 1).prod(1)
        hit = np.diff(1 - miss, axis=1, prepend=0.0)
    else:
        hit = p[:, :, :4].sum(1)
    return np.c_[hit.sum(1), hit[:, 1:].sum(1), p[:, :, 4].sum(1), hit, 1 - hit.sum(1)]


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    t, trade, first, _ = truth(z)
    s = timing(z)[0][use]
    actual = summary(np.concatenate([first, trade[:, :, None]], 2), False)
    rows = []
    with np.load(FILE) as f, np.load(OLD) as h:
        for k in b:
            for bank in (h, f):
                np.testing.assert_array_equal(bank[k], b[k])
        for split in ("strict", "teams", "maps"):
            err = {}
            for k in f.files:
                if not k.startswith(split + "_"):
                    continue
                mode = k.removeprefix(split + "_")
                p = f[k]
                v = summary(p, mode == "independent")
                loss = (v - actual) ** 2
                err[mode] = np.c_[loss[:, :3], loss[:, 3:].sum(1), ((p[:, :, 4] - trade) ** 2).sum(1)]
                if mode not in ("full", "independent", "sequence"):
                    continue
                for j, (event, clock, cuts) in enumerate(
                    (
                        ("help", t.min(1), (0.3, 0.5, 0.7)),
                        ("timely", t.min(1), (0.25, 0.35, 0.45)),
                        ("trade", s, (0.15, 0.25, 0.35)),
                    )
                ):
                    for cut in cuts:
                        sel = e.first_crossing(b, v[:, j], cut)
                        if not len(sel):
                            continue
                        good = sel[actual[sel, j] > 0.5]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=mode,
                                endpoint=event,
                                cut=cut,
                                n=len(sel),
                                eligible=len(units["round"][0]),
                                hits=len(good),
                                forecast=v[sel, j].mean(),
                                observed=actual[sel, j].mean(),
                                lead=np.median(clock[good] - 16) / 64 if len(good) else np.nan,
                            )
                        )
            base = (h[split + "_direct"][:, 1:3] - actual[:, [0, 2]]) ** 2
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            meta,
                            "race",
                            split,
                            scope,
                            k + "_vs_full",
                            ["help", "timely", "trade", "time", "trader"],
                            v,
                            a["full"],
                        )
                g.summarize(
                    rows,
                    meta,
                    "race",
                    split,
                    scope,
                    "direct_vs_full",
                    ["help", "trade"],
                    reduce(base),
                    a["full"][:, [0, 2]],
                )
                if scope == "round":
                    print(split, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelayscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
