"""Vesuvianite. Compare all-age line projections at +32 against prior fits.

All comparisons use the exact same late injury observations.
The quarter-second projection versus Here on the remaining roster
is primary. Half, omitted early clocks, and timing controls explore
why the late forecasts change. Only spectator data in development.
"""

import numpy as np
import pandas as pd
from axiniteprice16 import data, interactions, opposing
from scapolitemix16 import path as partial
from scapolitewalk16 import path as previous
from tourmaliniteprice16 import OUT, actors, bootstrap, common, counts, development, prices, read, score
from vesuvianitewalk16 import MAIN, SPLITS, TEST, path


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
            ref[k] = measure(p, rate, late, k)
        ref["partial"] = measure(read(z, partial(s, "walk")), rate, late, "partial")
        ref["single"] = measure(read(z, previous(s, "walk")), rate, late, "single")
        main = ref.pop("fresh")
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
                        model="fresh",
                        ref=key,
                        n=ok.sum(),
                        base=b[ok].mean(),
                        score=a[ok].mean(),
                        **stat[c]((b - a)[ok]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vesuvianiteprice.csv", index=False, float_format="%.10f")
    print(df.query("ref=='here' and task=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
