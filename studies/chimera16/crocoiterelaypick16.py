"""Retrospective identity of trader compared with simple alternatives.
No claim of prospective coverage. Use only trades with a choice.
Score first-crossing forecasts separately on the full cohort.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import degrees
from crocoitepulserays16 import refresh
from crocoitepulsescore16 import at, e, m, setup, slot, timing
from crocoiterelaychain16 import FILE, development, g, sample, targets


def main():
    d, z = development()[0], sample()
    b, use, units = setup(z)
    r = np.arange(len(b["r"]))
    a = at(z, 16)[use]
    i, j = b["i"], b["j"]
    s, v = (h[use] for h in timing(z))
    ids = np.arange(10)
    ally = (ids != j[:, None]) & (ids // 5 == j[:, None] // 5) & (a[:, :, 5] > 0)
    y = targets(z)[:, 2:]
    trade = y.sum(1) > 0
    sel = (ally.sum(1) >= 2) & trade
    from crocoiterolealert16 import plans

    sub = plans(b, sel)
    clear = refresh(z)[use, 1, :, :, 0][r, :, i]
    aim = degrees(a)[r, :, i]

    def distance(k):
        return np.linalg.norm(a[:, :, :3] - a[r, k, None, :3], axis=2)

    rank = dict(source=-distance(i), victim=-distance(j), angle=-aim, clear=clear * 200.0 - aim)
    rows = []
    with np.load(FILE) as f:
        for key in b:
            np.testing.assert_array_equal(f[key], b[key])
        for split in ("strict", "teams", "maps"):
            for key in ("full", "wrong", "direct", "snapshot"):
                rank[key] = f[split + "_" + key][:, -10:]
            miss = {}
            for key, p in rank.items():
                who = np.where(ally, p, -np.inf).argmax(1)
                miss[key] = 1 - y[r, who]
            for scope, (rr, reduce) in sub.items():
                err = {k: reduce(h[:, None]) for k, h in miss.items()}
                for k, w in err.items():
                    if k != "full":
                        g.summarize(
                            rows,
                            d.iloc[rr].reset_index(drop=True),
                            "choice",
                            split,
                            scope,
                            k + "_vs_full",
                            ["miss"],
                            w,
                            err["full"],
                        )
                if scope == "round":
                    print(split, len(rr), {k: round(float(1 - h.mean()), 4) for k, h in err.items()})
            p = rank["full"]
            for cut in (0.10, 0.15, 0.25, 0.35):
                top = p.argmax(1)
                chosen = e.first_crossing(b, p.max(1), cut)
                if not len(chosen):
                    continue
                good = chosen[y[chosen, top[chosen]] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design="named",
                        cut=cut,
                        n=len(chosen),
                        eligible=len(units["round"][0]),
                        hits=len(good),
                        other=trade[chosen].sum() - len(good),
                        useful=(s[good] >= 32).sum(),
                        forecast=p[chosen, top[chosen]].mean(),
                        observed=len(good) / len(chosen),
                        lead=np.median(s[good] - 16) / 64 if len(good) else np.nan,
                    )
                )
                if split == "strict" and cut == 0.25:
                    for choices in (
                        good,
                        chosen[~trade[chosen]],
                        chosen[(trade[chosen]) & (y[chosen, top[chosen]] == 0)],
                    ):
                        if len(choices):
                            h = choices[np.argmax(p[choices, top[choices]])]
                            meta = d.iloc[b["r"][h]]
                            print(
                                meta.demo,
                                meta["round"],
                                b["t"][h],
                                slot(i[h]),
                                slot(j[h]),
                                slot(top[h]),
                                p[h, top[h]],
                                slot(y[h].argmax()) if trade[h] else "none",
                                v[h],
                                s[h],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelaypick.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
