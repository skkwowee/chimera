"""Wulfenite. First plant call per eligible preplant round.
Compare all readings with current C4 holders who are moving or have
a recognized firearm. This observable filter cannot exclude every
ongoing attempt. Positive lead runs to recorded plant completion.
"""

import numpy as np
import pandas as pd
from johannseniteaudit16 import slot
from wulfenitescore16 import development, e, g, load, local, m, read
from wulfenitestance16 import FILE, RAYS, align, current, inventory


def groups(z, w, ix):
    c4, _ = inventory(z, w)
    holder = c4[ix].argmax(1)
    i = np.arange(len(ix))
    with np.load(RAYS) as f:
        vel = f["stride"][align(f, z)[ix]]
    gun = current(z)[0][ix, holder, :4].sum(1) > 0
    moving = np.linalg.norm(vel[i, holder], axis=1) >= 0.2
    held = c4[ix].any(1)
    return holder, dict(
        all=np.ones(len(ix), bool),
        moving=held & moving,
        armed=held & gun,
        still=held & ~moving & ~gun,
        other=held & (moving | gun),
    )


def main():
    z, _, bank = read(FILE)
    w = load(z)
    d = development()[0]
    ix, lag, u = local(z, w)
    meta = d.iloc[u["r"]].reset_index(drop=True)
    holder, masks = groups(z, w, ix)
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, mask in masks.items():
            i = np.flatnonzero(mask)
            truth = lag[:, None] <= np.array([320, 640])
            err = {k: (bank[split + "_" + k][:, :2] - truth) ** 2 for k in ("blank", "full")}
            g.summarize(
                rows,
                meta.iloc[i],
                "brier",
                split,
                name,
                "blank_vs_full",
                ["five", "ten"],
                err["blank"][i],
                err["full"][i],
            )
            for j, seconds in enumerate((5, 10)):
                p = bank[split + "_full"][:, j]
                for cut in (0.25, 0.5, 0.75, 0.9):
                    idx = e.first_crossing(u, np.where(mask, p, -1), cut)
                    if not len(idx):
                        continue
                    good = idx[truth[idx, j]]
                    rows.append(
                        dict(
                            panel="calls",
                            split=split,
                            scope=name,
                            design="full",
                            endpoint=str(seconds),
                            cut=cut,
                            n=len(idx),
                            eligible=len(np.unique(u["r"][i])),
                            hits=len(good),
                            false=len(idx) - len(good),
                            forecast=p[idx].mean(),
                            observed=truth[idx, j].mean(),
                            median_s=np.median(lag[good]) / 64 if len(good) else np.nan,
                            beyond3=(lag[good] > 192).sum(),
                            t_wins=(u["win"][idx] == (u["u"][idx] < 5)).sum(),
                        )
                    )
                    if split == "strict" and name == "all" and cut == 0.75:
                        for h in list(good[:1]) + list(good[lag[good] > 192][:1]) + list(idx[~truth[idx, j]][:2]):
                            rec = meta.iloc[h]
                            print(
                                seconds,
                                rec["pair"],
                                rec["map"],
                                rec["round"],
                                u["t"][h],
                                slot(u["u"][h]),
                                slot(holder[h]),
                                masks["still"][h],
                                p[h],
                                lag[h],
                                u["win"][h] == (u["u"][h] < 5),
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "wulfeniteaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
