"""Axinite. Measure directed interactions and spillover into outcome models.

Each pause gets equal weight. Cold pairs had no mutual damage in
the past 32 ticks and involve neither member of the initiating duel.
The flat and swap arms still know which players are present and
retain normal single-player inputs. Nofuture disables pair supervision
so only the shared outputs make sense there. This does not remove
other training targets. Intervals resample development series.
"""

import numpy as np
import pandas as pd
from axinitenet16 import MAIN, SPLITS, TEST, load, path
from tourmaliniteprice16 import OUT, actors, bank, bootstrap, common, counts, development, prices, read, score


def data():
    z = bank()
    a = load()
    m = a["age"] == 32
    for k in ("r", "tick", "v", "ten_live", "ten_y"):
        np.testing.assert_array_equal(a[k][m], z[k])
    for k in ("valid", "edge_y", "edge", "frag", "damage", "counter"):
        z[k] = a[k][m]
    return z


def opposing(z):
    i = np.arange(10)[None, :]
    free = (i != z["v"][:, None]) & (i != z["ten_k"][:, None])

    def reverse(x):
        return x.reshape(-1, 2, 5, 5)[:, ::-1].transpose(0, 1, 3, 2).reshape(-1, 10, 5)

    clean = free[:, :, None] & ~z["edge"][..., 23:].any(-1)
    return clean & reverse(clean) & z["valid"]


def interactions(z, p):
    return p[:, :, 352:].mean(0).reshape(len(z["r"]), 10, 5, 6)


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
        if k == "nofuture":
            return obj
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
        main = ref.pop("directed")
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
                        model="directed",
                        ref=key,
                        n=ok.sum(),
                        base=b[ok].mean(),
                        score=a[ok].mean(),
                        **stat[c]((b - a)[ok]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "axiniteprice.csv", index=False, float_format="%.10f")
    print(df.query("ref=='flat' and task=='pair_hit'").to_string(index=False))


if __name__ == "__main__":
    main()
