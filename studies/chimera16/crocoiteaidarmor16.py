"""Separate current armor from gear and damage taken since impact.
Compare side totals to number armored, worn armor, previous armor,
and equal live counts. No held-out death targets used at inference.
"""

import numpy as np
import pandas as pd
from crocoiteaidprice16 import inventory
from crocoiteaidscore16 import base, data, g, groups, m, price, truth
from crocoitescore16 import e
from johannseniteaudit16 import slot


def designs(z):
    x = base(z)
    pose = z["x"][:, 2]
    live = z["live"]
    sign = 2 * (np.arange(10) >= 5) - 1

    def gap(v):
        return (v * live * sign).sum(1)

    def cat(*cols):
        return np.column_stack([x, *cols])

    a = pose[:, :, 6] / 100
    prior = z["x"][:, 0, :, 6] / 100
    health = pose[:, :, 5] / 100
    gear = pose[:, :, 7] / 4500
    armor = gap(a)
    count = gap(a > 0)
    safe = gap((a > 0) * health)
    held = gap(gear * health)
    return dict(
        base=x,
        armor=cat(armor),
        previous=cat(gap(prior)),
        loss=cat(gap(prior - a)),
        count=cat(count),
        fresh=cat(gap(a >= 0.95)),
        worn=cat(gap((a > 0) & (a < 0.95))),
        both=cat(armor, count),
        armed=cat(count, safe),
        product=cat(armor, held),
        loaded=cat(count, held),
        gear=cat(gap(gear > 0.65), gap(gear > 0.2)),
        team=cat((a * live)[:, :5].sum(1), (a * live)[:, 5:].sum(1)),
        extra=cat(inventory(z)[1]),
    )


def main():
    d, z, bank = data()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    units = groups(z)
    rows = []
    arms = designs(z)
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        from crocoiteaidnet16 import keys

        q = keys(f["r"], f["tick"], f["i"], f["j"])
        idx = np.argsort(q)
        goal = keys(z["r"], z["tick"], z["i"], z["j"])
        ix = idx[np.searchsorted(q[idx], goal)]
        np.testing.assert_array_equal(q[ix], goal)
        lead = (f["remaining"][ix] - 32) / 64
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        scores = {}
        for key, x in arms.items():
            cost, direct = price(x, win, delta, cv)
            scores[key] = (bank[split + "_geometry"][:, 10:21] * cost).sum(1)
            if key in ("base", "armor", "count"):
                scores[key + "direct"] = direct
                scores[key + "full"] = (bank[split + "_full"][:, 10:21] * cost).sum(1)
        for scope, (r, reduce) in units.items():
            err = {name: reduce(((p - win) ** 2)[:, None]) for name, p in scores.items()}
            for name, v in err.items():
                if name != "armor":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        name + "_vs_armor",
                        ["win"],
                        v,
                        err["armor"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
        for name in ("armor", "base", "count"):
            t = z["j"] < 5
            y = np.where(t, win, 1 - win)
            p = np.where(t, scores[name], 1 - scores[name])
            for cut in (0.65, 0.8, 0.9):
                i = e.first_crossing(z, p, cut)
                hit = i[y[i] > 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design=name,
                        endpoint="win",
                        n=len(i),
                        cut=cut,
                        eligible=len(np.unique(z["r"])),
                        hits=len(hit),
                        forecast=p[i].mean(),
                        observed=y[i].mean(),
                        median_s=np.median(lead[hit]),
                    )
                )
        if split == "strict":
            first = e.first_crossing(z, np.ones(len(win)), 0.5)
            change = scores["armor"] - scores["base"]
            for success in (True, False):
                ids = first[((2 * win[first] - 1) * change[first] > 0) == success]
                q = ids[np.argmax(abs(change[ids]))]
                row = d.iloc[z["r"][q]]
                print(
                    row.demo,
                    row["round"],
                    z["t"][q],
                    slot(z["i"][q]),
                    slot(z["j"][q]),
                    scores["base"][q],
                    scores["armor"][q],
                    win[q],
                    z["x"][q, 2, :, 6] * z["live"][q],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidarmor.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
