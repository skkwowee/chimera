"""Borrow from isolated or unrelated kills while keeping repeat paths."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlsoft16 import FILE, OUT, PRICE, SPLITS, forecasts, labels, load, losses, score, values


def reserve(x, p):
    raw = x.sum(1)
    mass = x[:, :, :36].sum(2)
    u = mass[:, 2]
    single = mass[:, 1]
    want = p[:, 0] - u
    for name, v in forecasts(x, p):
        if name in ("raw", "mix"):
            yield name, v
    for name, ix in [("same", [5]), ("opposite", [4]), ("other", [4, 5]), ("full", [3, 4, 5])]:
        donor = x[:, ix].sum(1)
        available = mass[:, ix].sum(1)
        for share in (0.0, 0.5, 1.0):
            if share == 0 and name != "other":
                continue
            # Split desired change across two donors. Remainder goes
            # to one-kill paths if the first donor is short.
            delta = np.where(u > 0, want, 0)
            primary = np.where(available > 0, np.minimum(0.85 * available, delta * share), 0)
            extra = np.where(single > 0, np.minimum(0.85 * single, delta - primary), 0)
            increase = primary + extra

            def change(value, amount, q):
                return value * (amount / q.clip(1e-100))[:, None]

            v = raw + change(x[:, 2], increase, u) - change(donor, primary, available) - change(x[:, 1], extra, single)
            y = mass[:, 2:].copy()
            y[:, 0] += increase
            y[:, np.array(ix) - 2] *= (1 - primary / available.clip(1e-100))[:, None]
            assert v.min() >= -1e-12 and y.min() >= -1e-12
            np.testing.assert_allclose(v[:, :36].sum(1), 1, atol=1e-8)
            if 3 not in ix:
                np.testing.assert_array_equal(y[:, 1], mass[:, 3])
            yield name + str(int(100 * share)), (v, y)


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
                for name, (v, y) in reserve(a[k], a[k + "_order"]):
                    val[name] = values(b, v, f[split + "_volume_price"])
                    events[name] = np.c_[losses(trade.astype(float), y[:, 0]), losses(streak.astype(float), y[:, 1])]
                    print(k, name, int(val[name][:, -1].sum()))
                for ref in ("raw", "mix", "other50"):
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlreserve.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
