"""Anorthite. Score whether reciprocal cues improve pair forecasts.

Compare strict, teams, maps and maps excluding same-series training.
Average the loss over valid opponents within pause. Cold excludes
both members of the first encounter and dyads with gun damage in
the past half second. Check the original strict controls reproduce.
All prices and fitted forecasts use training games only. Development
studies, with intervals conditional on the forecasts.
"""

import numpy as np
import pandas as pd
from anorthitenet16 import MAIN, SPLITS, TEST, path
from axinitenet16 import path as previous
from axiniteprice16 import data, interactions, opposing
from axinitetime16 import path as prior
from tourmaliniteprice16 import OUT, actors, bootstrap, common, counts, development, prices, read, score


def main():
    z = data()
    design = common(z)
    y = z["edge_y"]
    masks = dict(pair=z["valid"], cold=opposing(z))
    slot = np.arange(10)[None, :]
    other = z["ten_live"] & (slot != z["v"][:, None]) & (slot != z["ten_k"][:, None])

    def measure(p, rate, late, k):
        core = p[:, :, :352]
        obj = score(z, core, truth, rate, late)
        obj["neural"] = core[:, :, 111].mean(0)
        e = (actors(core)[:, :, :12] - z["ten_y"]) ** 2
        for name, c in (("shot", 3), ("fast_hit", 5), ("hit", 6), ("kill_safe", 8), ("trade_safe", 10)):
            obj[name + "_rest"] = (e[:, :, c] * other).sum(1) / other.sum(1).clip(1)

        pred = interactions(z, p)
        assert not pred[~masks["pair"]].any()
        pair_error = (pred - y) ** 2
        for scope, m in masks.items():
            total = (pair_error * m[:, :, :, None]).sum((1, 2)) / m.sum((1, 2))[:, None].clip(1)
            for j, label in enumerate(("immediate", "hit", "kill", "safe", "trade", "trade_safe")):
                obj[scope + "_" + label] = total[:, j]
        return obj

    group = development()[0]
    full = np.ones(len(y), bool)
    cold = masks["cold"].any((1, 2))
    stat = {False: bootstrap(group, z["r"]), True: bootstrap(group, z["r"][cold])}
    truth = counts(z["ten_live"], z["ten_y"][:, :, 2].astype(float), z["side"])
    rows = []
    for s in SPLITS:
        direct, rate = prices(z, s, design)
        _, late = prices(z, s, design, (3, 4, 5, 9, 10, 11))
        ref = dict(ledger=dict(win=direct, neural=direct))
        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            if s == "strict" and k in ("mirror", "companion"):
                np.testing.assert_array_equal(p, read(z, prior(s, k)))
            ref[k] = measure(p, rate, late, k)
        for k in ("directed", "flat"):
            ref[k] = measure(read(z, previous(s, k)), rate, late, k)
        main = ref.pop("mirror")
        for key, x in ref.items():
            for task, b in x.items():
                a = main[task]
                if task in ("win", "project", "neural"):
                    b = (b - z["win"]) ** 2
                    a = (a - z["win"]) ** 2
                c = task.startswith("cold_")
                ok = cold if c else full
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        model="mirror",
                        ref=key,
                        n=ok.sum(),
                        base=b[ok].mean(),
                        score=a[ok].mean(),
                        **stat[c]((b - a)[ok]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anorthiteprice.csv", index=False, float_format="%.10f")
    print(df.query("ref=='companion' and task=='pair_hit'").to_string(index=False))


if __name__ == "__main__":
    main()
