"""Augite. Evaluate the round objective at unchanged prices.

Compare guidance by observed training wins to supervision by
realized training injuries and omitting the auxiliary loss.
All report the same 36-state integration at test. High selects
readings where the predicted difference between one additional
enemy or ally death by itself exceeds 25 percentage points.
Development only.
"""

import numpy as np
import pandas as pd
from aegirineprice16 import OLD, OUT, SAVE, assess_one, injury, label, law, local, models, selected, team, terms
from augitescale16 import FILE as BASE
from augitescale16 import development, pack, read, targets
from augiteutility16 import FILE


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = terms(pack(targets(z)[0][m]))
    truth = team(np.eye(36)[idx[m]])
    killer = local(z)[m] == z["killer"][m, None]
    keep = np.ones(m.sum(), bool)
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = {k: v.astype(float) for k, v in models(FILE, z, m, s).items()}
        raw["plain"] = models(BASE, z, m, s)["n960"].astype(float)
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        with np.load(SAVE) as f:
            for key in ("r", "tick", "killer", "dt"):
                np.testing.assert_array_equal(f[key], z[key][m])
            rates = f[s + "_base_rates"]
            state = f[s + "_base_state"]
        pred = {}
        for k, v in raw.items():
            u = law(v, cross)
            a = team(u)
            pred[k] = dict(terms(v), balance=a["balance"], joint=a["joint"], win=(rates * u).sum(1))
        for k in ("full", "finish", "fallen", "death", "safe_pair", "switch_pair", "balance", "joint", "win"):
            value = z["win"][m] if k == "win" else (truth if k in ("balance", "joint") else actual)[k]
            forecasts = {key: a[k] for key, a in pred.items() if k in a}
            if k == "win":
                forecasts["state"] = state
            for ref in ("outcome", "teacher"):
                if ref not in forecasts:
                    continue
                assess_one(rows, here, fr, s, keep, "all", k, value, forecasts, ref)
                if k in ("full", "balance", "win"):
                    assess_one(rows, here, fr, s, rates[:, 18] - rates[:, 3] > 0.25, "high", k, value, forecasts, ref)
                if k in ("death", "fallen"):
                    assess_one(
                        rows,
                        here,
                        fr,
                        s,
                        keep,
                        "trade",
                        k,
                        value[killer],
                        {key: a[killer] for key, a in forecasts.items()},
                        ref,
                    )
        print(s, {k: round(float(((v["win"] - z["win"][m]) ** 2).mean()), 7) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "augitegrad.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
