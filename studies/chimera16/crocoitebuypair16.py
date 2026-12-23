"""Does the defence need to be at the same site? Swap CT site
labels but preserve within-side reach before recomputing summaries.
A fixed swap can be learnt by a linear classifier, so the primary
control sorts independently by CT reach, removing alignment. Also
test impact-time positions, current mobility, HP and side subsets.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import data, g, groups, m, plans, price, truth
from crocoitebuynet16 import FILE
from crocoitebuysite16 import approach, rotate
from crocoitebuystrata16 import slices


def arms(d, z):
    x = designs(z)["armed"]
    live = z["live"]
    hp = z["x"][:, 2, :, 5] / 100
    peer = rotate(live)
    row = np.arange(len(x))[:, None]
    t = (z["t"] - z["start"]) / 6400

    def a(h):
        return approach(d, dict(x=z["x"][:, [h, h]], r=z["r"], live=live))[:, :, :, 0]

    now, old = a(2), a(0)

    def summary(key):
        p = old if key == "prior" else now
        out = []
        order = np.argsort(-p[:, :5].sum(1), axis=1, kind="stable")
        for i, sl in enumerate((slice(0, 5), slice(5, 10))):
            if key == ("ct" if i == 0 else "t"):
                continue
            if i and key == "independent":
                order = np.argsort(-p[:, sl].sum(1), axis=1, kind="stable")
            if i and key == "swap":
                order = order[:, ::-1]
            v = np.take_along_axis(p[:, sl], order[:, None], axis=2)
            health = hp[row, peer] if key in ("wrong", "ctwrong" if i else "twrong") else hp
            out.extend([v.max(1), v.sum(1)])
            if key != "nohp":
                out.append((v * health[:, sl, None]).sum(1))
            out.append((v > 0.6).sum(1))
            if key == "move":
                before = np.take_along_axis(old[:, sl], order[:, None], axis=2)
                out.extend([(v - before).sum(1), (v - before).max(1)])
        u = np.column_stack(out)
        return np.c_[x, u, u * t[:, None]]

    return {
        k: summary(k)
        for k in ("aligned", "independent", "swap", "t", "ct", "prior", "wrong", "twrong", "ctwrong", "move", "nohp")
    }


def main():
    d, z, f = data(FILE)
    x = arms(d, z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = f[split + "_combined"][:, 10:21]
        scores = {}
        for k, v in x.items():
            cost, _ = price(v, win, delta, cv)
            scores[k] = (p * cost).sum(1)
        np.testing.assert_allclose(scores["aligned"], scores["swap"], atol=1e-8)
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((v - win) ** 2)[:, None]) for k, v in scores.items()}
            for k, v in err.items():
                if k != "aligned":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        k + "_vs_aligned",
                        ["win"],
                        v,
                        err["aligned"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuypair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
