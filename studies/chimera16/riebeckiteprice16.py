"""Riebeckite. Does current firepower change round odds?

Repeat Akaganeite branch pricing with the 36 injury outcomes
and one training reading sampled per kill. Compare adding current
team totals of weapon family, loaded status, switch and attack
delay summaries to the state model alone and to branch pricing.
Integrate over the same injury forecasts to isolate direct price
effects. Fit prices only on the corresponding development folds.
Use all clocks for fitting. Save quarter-second estimates only.
"""

import numpy as np
import pandas as pd
from akaganeiteprice16 import OUT, assess_one, branches, injury, label
from crocidolitefold16 import combine, reduce, selected, table_for, transfer
from ferberiteprice16 import choose_rows, design, groups, price
from riebeckitebase16 import FILE as OLD
from riebeckiteready16 import CACHE, columns, development, loadkit, local, read

SAVE = CACHE / "riebeckiteprice-odds-local.npz"


def law(q, cross):
    table, _, w = table_for(reduce(q), cross)
    return combine(transfer(table, w))


def equipment(z, kit, key):
    raw = columns(z, kit, key)
    y = raw[np.arange(len(raw))[:, None], local(z)]
    held = y.reshape(len(y), 2, 5, -1)
    # Count eight weapon groups and selected readiness fields.
    total = held[:, :, :, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 14, 16, 18, 19, 21]].sum(2)
    return (total[:, 1] - total[:, 0]).astype(float)


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    kit = loadkit(z)
    x = design(z, d)[0]
    inputs = dict(base=x)
    for k in ("kit", "stale", "family", "load", "timing"):
        inputs[k] = np.c_[x, equipment(z, kit, k)]
    m = z["dt"] == 16
    select = choose_rows(z)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    truth = np.eye(36)[idx]
    v = branches(z, True)
    null = np.zeros((len(x), 1, 0))
    here = dict(r=z["r"][m])
    fr = frame.iloc[m].reset_index(drop=True)
    rows = []
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        q = selected(OLD, z, s, m, ["flat", "cross"])
        base = law(q["flat"], q["cross"].reshape(-1, 25, 3, 3))
        odds = {}
        for k, u in inputs.items():
            if k not in ("base", "kit") and s != "strict":
                continue
            direct = price(z, u, null, np.ones((len(x), 1)), select, cv)[m, 0]
            rates = price(z, u, v, truth, select, cv)[m]
            odds[k + "_state"] = direct
            odds[k] = (base * rates).sum(1)
            if k in ("base", "kit"):
                save[s + "_" + k + "_rates"] = rates
        for name, p in odds.items():
            save[s + "_" + name] = p
        if s == "strict":
            np.testing.assert_allclose(((odds["base"] - z["win"][m]) ** 2).mean(), 0.136213781, atol=1e-7)
        for ref in ("kit", "kit_state"):
            assess_one(rows, here, fr, s, np.ones(m.sum(), bool), "all", "win", z["win"][m], odds, ref)
        print(s, {k: round(float(((v - z["win"][m]) ** 2).mean()), 7) for k, v in odds.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "riebeckiteprice.csv", index=False, float_format="%.9f")
    np.savez(SAVE, **save)


if __name__ == "__main__":
    main()
