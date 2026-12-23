"""Separate source/victim dependence from other interactions.
Hard switch to independent after fatal damage is exploratory and
was suggested by an earlier comparison on the same development rows.
The most likely death pattern is not itself used to price wins.
"""

import numpy as np
import pandas as pd
from crocoitebranchduel16 import FILE as DUEL
from crocoitebranchscore16 import BITS, FILE, at, designs, g, load, loss, m, price, slices
from crocoitescore16 import e
from johannseniteaudit16 import slot


def pair(z, p, code):
    q = np.arange(len(code))
    i, j = z["i"], z["j"]
    # Columns 0..3 correspond to neither, shooter only, victim only, both.
    from crocoitebranchnet16 import A, B

    v = p @ np.c_[BITS, BITS[:, A] * BITS[:, B]]
    lookup = np.zeros((10, 10), int)
    lookup[A, B] = lookup[B, A] = 10 + np.arange(45)
    both = v[q, lookup[i, j]]
    a = v[q, i]
    b = v[q, j]
    return np.c_[1 - a - b + both, a - both, b - both, both], (BITS[code, i] + 2 * BITS[code, j]).astype(int)


def main():
    d, z, code = load()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = BITS[code, 5:].sum(1) - BITS[code, :5].sum(1)
    x = designs(d, z)["surviving"]
    units = slices(z)
    fatal = z["dmg"] >= at(z, -1)[np.arange(len(code)), z["j"], 5]
    names = ["joint", "margin", "win", "duel", "both"]
    rows = []
    with np.load(FILE) as f, np.load(DUEL) as b:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost, direct = price(x, win, delta, cv)
            independent = f[split + "_independent"]
            err = {}
            for key in ["independent", "joint", "constant", "switch"] + [
                k.removeprefix(split + "_") for k in b.files if k.startswith(split + "_")
            ]:
                if key == "switch":
                    p = np.where(fatal[:, None], independent, b[split + "_pair"])
                else:
                    p = (b if split + "_" + key in b else f)[split + "_" + key]
                v = loss(z, p, code, win, cost)
                h, obs = pair(z, p, code)
                err[key] = np.c_[v[:, [0, 2, 9]], ((h - np.eye(4)[obs]) ** 2).sum(1), (h[:, 3] - (obs == 3)) ** 2]
                if key not in ("pair", "independent"):
                    continue
                for cut in (0.5, 0.7, 0.85):
                    prob = h[:, 2]
                    sel = e.first_crossing(z, np.where(fatal, -1, prob), cut)
                    if not len(sel):
                        continue
                    correct = obs[sel] == 2
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="live",
                            design=key,
                            endpoint="victim_only",
                            n=len(sel),
                            eligible=len(units["live"][0]),
                            cut=cut,
                            hits=correct.sum(),
                            forecast=prob[sel].mean(),
                            observed=correct.mean(),
                        )
                    )
                    if split == "strict" and cut == 0.7 and key == "pair":
                        for good in (True, False):
                            ids = sel[correct == good]
                            if not len(ids):
                                continue
                            i = ids[prob[ids].argmax()]
                            r = d.iloc[z["r"][i]]
                            print(r.demo, r["round"], z["t"][i], slot(z["i"][i]), slot(z["j"][i]), h[i], obs[i])
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(v) for k, v in err.items()}
                for k, v in a.items():
                    if k != "pair":
                        g.summarize(rows, meta, "law", split, scope, k + "_vs_pair", names, v, a["pair"])
                g.summarize(
                    rows,
                    meta,
                    "law",
                    split,
                    scope,
                    "direct_vs_pair",
                    ["win"],
                    reduce(((direct - win) ** 2)[:, None]),
                    a["pair"][:, [2]],
                )
                if scope in ("round", "live"):
                    print(split, scope, {k: v.mean(0).round(6).tolist() for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebranchcompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
