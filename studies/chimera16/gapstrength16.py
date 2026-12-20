"""Development-only concentration robustness at the first quiet snapshot.

Each slope is covariance divided by local concentration SD. Correction
subtracts uniform exposure floors by living count. Strongest groups maximize
the single deletion drop. Double deletion removes both winners of the
separate searches and is an outcome-selected sensitivity test only.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def stats(x, y, g):
    x = x - x.mean()
    y = y - y.mean()
    n = g.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    mat = np.c_[np.ones(len(g)), x, y, x * x, x * y]
    sums = np.zeros((n, 5))
    np.add.at(sums, g, mat)
    a, b, c, u, v = (w @ sums).T
    boot = (v - b * c / a) / np.sqrt(a * u - b * b)
    return dict(
        rounds=len(x),
        series=n,
        slope=np.mean(x * y) / x.std(),
        low=np.quantile(boot, 0.025) if n >= 3 else np.nan,
        high=np.quantile(boot, 0.975) if n >= 3 else np.nan,
    )


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gappool-{split}-local.npz")
        k = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [k[key] for key in ("r", "e", "i", "j")]
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        cut = choose(rd, f.seconds.to_numpy(), r >= 0)
        assert len(cut) == 772
        frame = f.iloc[cut]
        y = frame.win.to_numpy() - np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r[cut]]
        mass = np.zeros((len(r), 10))
        for slot in (i, j):
            np.add.at(mass, (e, slot), z["total"])
        a = mass[cut].reshape(-1, 2, 5)
        counts = (a > 0).sum(2)
        hhi = ((a / a.sum(2, keepdims=True)) ** 2).sum(2)
        raw = hhi[:, 0] - hhi[:, 1]
        excess = raw - 1 / counts[:, 0] + 1 / counts[:, 1]
        series = pd.factorize(frame.series)[0]
        for name, x in dict(raw=raw, corrected=excess, full=raw).items():
            mask = (counts == 5).all(1) if name == "full" else np.ones(len(x), bool)
            cases = [("all", "all", mask)]
            for key, labels in dict(series=series, maps=frame["map"].to_numpy()).items():
                for value in np.unique(labels):
                    cases.append((key, str(value), mask & (labels == value)))
            worst = {}
            for kind, label, m in cases:
                rec = dict(split=split, signal=name, group=kind, label=label)
                part = stats(x[m], y[m], pd.factorize(series[m])[0])
                if kind != "all":
                    other = mask & ~m
                    leave = stats(x[other], y[other], pd.factorize(series[other])[0])
                    rec.update({f"omit_{k}": v for k, v in leave.items()})
                    if kind not in worst or leave["slope"] < worst[kind][0]:
                        worst[kind] = (leave["slope"], label, other)
                rows.append(dict(**rec, **part))
            _, s, b = worst["series"]
            _, u, c = worst["maps"]
            m = b & c
            rows.append(
                dict(
                    split=split,
                    signal=name,
                    group="exclude_both",
                    label=f"{s}_{u}",
                    **stats(x[m], y[m], pd.factorize(series[m])[0]),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapstrength.csv", index=False)
    print(out.query("group in ['all','exclude_both']").iloc[:, :9].round(4).to_string(index=False))
    print(
        out.query("group in ['maps','series']")
        .groupby(["split", "signal", "group"])
        .agg(positive=("slope", lambda z: (z > 0).sum()), min_omit=("omit_slope", "min"))
        .round(4)
    )


if __name__ == "__main__":
    main()
