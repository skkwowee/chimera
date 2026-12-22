"""Aegirine. Compare 960 to 480 updates on identical problems.

Include prior Riebeckite, direct state prices, and the cheaper
training arms. Score exposure, death, original killer trade and
round predictions. Development only.
"""

import numpy as np
import pandas as pd
from aegirineprice16 import (
    OLD,
    OUT,
    PRIOR,
    SAVE,
    assess_one,
    injury,
    label,
    law,
    local,
    models,
    points,
    selected,
    team,
    terms,
)
from aegirinerace16 import CACHE, FILE, development, labels, pack, read, targets

LONG = CACHE / "aegirinescale-paths-local.npz"


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = terms(pack(targets(z)[0][m]))
    actual.update(points(labels(z)[m]))
    truth = team(np.eye(36)[idx[m]])
    killer = local(z)[m] == z["killer"][m, None]
    keep = np.ones(m.sum(), bool)
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = {}
        times = {}
        for file, tag in ((LONG, "long"), (FILE, "short")):
            v = models(file, z, m, s)
            for k in ("plain", "race"):
                raw[tag + k] = v[k].astype(float)
            times[tag + "race"] = points(v["time_race"].astype(float))
        raw["kit"] = selected(PRIOR, z, s, m, ["kit"])["kit"]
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
            if k in times:
                pred[k].update(times[k])
        for k in (
            "time",
            "source",
            "eight",
            "sixteen",
            "half",
            "full",
            "finish",
            "fallen",
            "death",
            "safe_pair",
            "switch_pair",
            "balance",
            "joint",
            "win",
        ):
            value = z["win"][m] if k == "win" else (truth if k in ("balance", "joint") else actual)[k]
            forecasts = {key: a[k] for key, a in pred.items() if k in a}
            if k == "win":
                forecasts["state"] = state
            for ref in ("longrace", "longplain"):
                if ref not in forecasts:
                    continue
                assess_one(rows, here, fr, s, keep, "all", k, value, forecasts, ref)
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
    pd.DataFrame(rows).to_csv(OUT / "aegirinegain.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
