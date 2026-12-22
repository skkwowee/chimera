"""Aegirine. Score timed first hits, finishers, replies and wins.

Repeat the per-player and round comparisons at fixed injury prices.
Use Plain for the longer training control and Kit for the earlier
short training recipe. Compare held time and source predictions
only from models with timing supervision. Development only.
"""

import numpy as np
import pandas as pd
from aegirinerace16 import FILE, MAIN, TEST, development, labels, pack, read, targets
from arfvedsonitescore16 import models
from crocidolitescore16 import terms
from ferberiteduel16 import local
from lepidocrocitescore16 import team
from riebeckiteprice16 import OLD, OUT, SAVE, assess_one, injury, label, law, selected
from riebeckiteready16 import FILE as PRIOR


def points(q):
    return dict(
        time=q, source=q.sum(3), eight=q[:, :, :, :2].sum(3), sixteen=q[:, :, :, :3].sum(3), half=q[:, :, :, :4].sum(3)
    )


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
        arrays = models(FILE, z, m, s)
        raw = {k: v.astype(float) for k, v in arrays.items() if not k.startswith("time_")}
        assert set(raw) == set(MAIN + (TEST if s == "strict" else ()))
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
            if "time_" + k in arrays:
                pred[k].update(points(arrays["time_" + k].astype(float)))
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
            for ref in ("race", "plain"):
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
    pd.DataFrame(rows).to_csv(OUT / "aegirineprice.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
