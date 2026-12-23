"""Price finishing the victim with and without trades, contrasting
the same marginal finish forecast. Branch gaps are associations.
"""

import numpy as np
import pandas as pd
from crocoitepulsebridge16 import LAW, MARGIN, branch, deaths, m, price, setup, updated
from crocoitepulsescore16 import e
from crocoiterelaychain16 import FILE, development, g, sample, targets


def main():
    z = sample()
    d = development()[0]
    b, use, units = setup(z)
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    state = targets(z)
    code = (state.argmax(1)).clip(0, 2)
    margin = MARGIN[deaths(z)]
    rows = []
    with np.load(FILE) as f, np.load(LAW) as h:
        for k in b:
            for bank in (f, h):
                np.testing.assert_array_equal(bank[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            cost, direct = price(x, y, margin, cv)
            all_players = (h[split + "_full"][:, :11] * cost).sum(1)
            v = branch(x, y, sign, code, 3, cv)
            w = branch(x, y, sign, (code > 0).astype(int), 2, cv)
            pred = {"direct": direct, "half": (all_players + direct) / 2}
            for key in ("full", "wrong", "snapshot", "flat"):
                p = f[split + "_" + key]
                pr = p[:, 2:].sum(1)
                mass = np.c_[p[:, :2], pr]
                pred[key] = (mass * v).sum(1)
                pred[key + "mix"] = (pred[key] + all_players) / 2
                if key == "full":
                    pred["finish"] = p[:, 0] * w[:, 0] + (1 - p[:, 0]) * w[:, 1]
                    pred["finishmix"] = (pred["finish"] + all_players) / 2
                    for cut in (0.15, 0.25, 0.35):
                        sel = e.first_crossing(b, pr, cut)
                        if not len(sel):
                            continue
                        gap = sign[sel] * (v[sel, 2] - v[sel, 1])
                        rows.append(
                            dict(
                                panel="branch",
                                split=split,
                                scope="first",
                                design=key,
                                cut=cut,
                                n=len(sel),
                                untraded=(0.5 + sign[sel] * (v[sel, 1] - 0.5)).mean(),
                                traded=(0.5 + sign[sel] * (v[sel, 2] - 0.5)).mean(),
                                gap=gap.mean(),
                                mass=(pr[sel] * gap).mean(),
                            )
                        )
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                a = {k: reduce(((v - y) ** 2)[:, None]) for k, v in pred.items()}
                for k, v in a.items():
                    if k != "fullmix":
                        g.summarize(rows, meta, "round", split, scope, k + "_vs_fullmix", ["win"], v, a["fullmix"])
                g.summarize(rows, meta, "round", split, scope, "finish_vs_full", ["win"], a["finish"], a["full"])
                if scope == "round":
                    print(split, {k: round(float(v.mean()), 7) for k, v in a.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterelaybridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
