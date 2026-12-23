"""Evaluate joint exchange forecasts and replay timing.
Same poses on all arms. The binary head comparator is multi-task.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import k as log
from crocoitepulselaw16 import FILE as LAW
from crocoitepulsepath16 import FILE, at, development, g, outcomes, sample, table, timing
from crocoitepulsescore16 import e, m, setup, slot


def delay(z, use):
    slot = np.arange(10)
    key = (100 * z["r"][:, None].astype(np.int64) + 10 * slot + z["i"][:, None]) * 10**7 + z["t"][:, None]
    pair = log.events()["pair"]
    first = np.append(pair, 10**17)[np.searchsorted(pair, key + 17)] - key
    ally = (slot // 5 == z["j"][:, None] // 5) & (slot != z["j"][:, None]) & (at(z, 16)[:, :, 5] > 0)
    return np.where(ally, first, 129).min(1)[use]


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    code = outcomes(z)
    y = table()[code]
    support = delay(z, use)
    np.testing.assert_array_equal(y[:, 1], support <= 128)
    s, v = (h[use] for h in timing(z))
    names = ["duel", "support", "trade", "both", "shooter", "victim", "rescue"]
    rows = []
    with np.load(FILE) as f, np.load(LAW) as law:
        for key in b:
            for bank in (f, law):
                np.testing.assert_array_equal(b[key], bank[key])
        for split in ("strict", "teams", "maps"):
            p = {k.removeprefix(split + "_"): f[k] for k in f.files if k.startswith(split + "_")}
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                err = {k: reduce((h - y) ** 2) for k, h in p.items()}
                for k, h in err.items():
                    if k != "full":
                        g.summarize(rows, meta, "path", split, scope, k + "_vs_full", names, h, err["full"])
                base = law[split + "_full"][:, 21]
                g.summarize(
                    rows,
                    meta,
                    "path",
                    split,
                    scope,
                    "law_vs_full",
                    ["duel"],
                    reduce(((base - y[:, 0]) ** 2)[:, None]),
                    err["full"][:, [0]],
                )
                if scope == "round":
                    print(split, {k: h.mean(0).round(6).tolist() for k, h in err.items()})
            for key in ("full", "direct"):
                for j, clock, cuts in (
                    (1, support, (0.3, 0.5, 0.7)),
                    (2, s, (0.15, 0.25, 0.35)),
                    (6, s, (0.15, 0.25, 0.35)),
                ):
                    val = p[key][:, j]
                    for cut in cuts:
                        sel = e.first_crossing(b, val, cut)
                        if not len(sel):
                            continue
                        good = sel[y[sel, j] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                split=split,
                                scope="first",
                                design=key,
                                endpoint=names[j],
                                cut=cut,
                                n=len(sel),
                                eligible=len(units["round"][0]),
                                hits=len(good),
                                useful=((clock[good] - 16) >= 16).sum(),
                                forecast=val[sel].mean(),
                                observed=y[sel, j].mean(),
                                lead=np.median(clock[good] - 16) / 64 if len(good) else np.nan,
                            )
                        )
                        if (
                            key == "full"
                            and split == "strict"
                            and ((j == 1 and cut == 0.5) or (j == 2 and cut == 0.25))
                        ):
                            for ids in (good[clock[good] >= 32], sel[y[sel, j] == 0]):
                                if len(ids):
                                    a = ids[np.argmax(val[ids])]
                                    h = d.iloc[b["r"][a]]
                                    print(
                                        names[j],
                                        h.demo,
                                        h["round"],
                                        b["t"][a],
                                        slot(b["i"][a]),
                                        slot(b["j"][a]),
                                        val[a],
                                        s[a],
                                        v[a],
                                        support[a],
                                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulsepathscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
