"""Is winner improvement just from reducing repeat-shooter forecasts?"""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlsoft16 import FILE, OUT, PRICE, SPLITS, forecasts, labels, load, losses, score, values


def placebo(x, p):
    m = x[:, :, :36].sum(2)
    u = m[:, 2]
    repeated = m[:, 3]
    for name, (v, y) in forecasts(x, p):
        if name in ("raw", "mix"):
            yield name, (v, y)
        if name == "mix":
            drop = repeated - y[:, 1]

    def shift(name, dest, amount):
        # No new trajectory types. Keep at least 10% of every source class.
        pool = m[:, dest].sum(1)
        a = np.where((pool > 0) & (repeated > 0), np.clip(amount, -0.90 * pool, 0.90 * repeated), 0.0)
        weight = np.ones_like(m)
        weight[:, dest] += (a / pool.clip(1e-100))[:, None]
        weight[:, 3] -= a / repeated.clip(1e-100)
        assert weight.min() > 0.099
        v = (x * weight[:, :, None]).sum(1)
        np.testing.assert_allclose(v[:, :36].sum(1), 1, atol=1e-8)
        return name, (v, (weight * m)[:, 2:])

    for name, dest in [("trade", [2]), ("cross", [4]), ("quiet", [0]), ("single", [1]), ("other", [5])]:
        yield shift(name, dest, drop)
        yield shift("flat" + name, dest, 0.1 * repeated)
    yield shift("direct", [2], p[:, 0] - u)


def main():
    b, z, d, plan = load()
    trade, streak, times, groups, tie = labels(b, z)
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            for mode in ("pad", "step"):
                k = split + "_" + mode
                val = {}
                events = {}
                for name, (v, y) in placebo(a[k], a[k + "_order"]):
                    val[name] = values(b, v, f[split + "_volume_price"])
                    events[name] = np.c_[losses(trade.astype(float), y[:, 0]), losses(streak.astype(float), y[:, 1])]
                    print(k, name, int(val[name][:, -1].sum()))
                for ref in ("raw", "mix", "trade"):
                    score(
                        rows,
                        d,
                        {"all": plan["all"]},
                        split,
                        mode,
                        val,
                        ["win", "nll", "dead", "swing", "count_log", "zero"],
                        ref,
                    )
                    score(
                        rows,
                        d,
                        {"untied": groups["all"]},
                        split,
                        mode,
                        events,
                        ["trade", "trade_log", "streak", "streak_log"],
                        ref,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlplacebo.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
