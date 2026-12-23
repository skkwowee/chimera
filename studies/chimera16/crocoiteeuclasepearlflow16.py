"""Test where trade probability should come from. Balance expected losses
for both sides by moving single kills into paired kills and quiet paths."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlsoft16 import FILE, OUT, PRICE, SPLITS, forecasts, labels, load, losses, score, values

COUNT = np.stack(np.divmod(np.arange(36), 6), axis=1)


def rebalance(x, p):
    raw = x.sum(1)
    m = x[:, 2:, :36].sum(2)
    trade = x[:, 2]
    u = m[:, 0]
    single = x[:, 1]
    quiet = x[:, 0]
    # The two single-victim strata have disjoint actor support.
    left = np.zeros_like(single)
    left[:, 6] = single[:, 6]
    left[:, 36:41] = single[:, 36:41]
    right = single - left
    actors = np.stack([quiet, left, right, trade], axis=1)
    mass = actors[:, :, :36].sum(-1)
    unit = actors / mass.clip(1e-100)[:, :, None]
    counts = unit[:, 3, :36] @ COUNT
    valid = (mass > 0).all(1)

    def stretch(name, goal, coeff):
        delta = goal - u
        change = delta[:, None] * coeff
        # Keep at least 5% of each original stratum.
        limit = np.min(np.divide(0.95 * mass, -change, out=np.ones_like(change), where=change < 0), axis=1)
        change *= np.minimum(1, limit)[:, None] * valid[:, None]
        y = m.copy()
        y[:, 0] += change[:, 3]
        v = raw + (unit * change[:, :, None]).sum(1)
        np.testing.assert_allclose(v[:, :36].sum(1), 1, atol=1e-8)
        assert v.min() > -1e-12
        if name.startswith("balance"):
            np.testing.assert_allclose(v[:, :36] @ COUNT, raw[:, :36] @ COUNT, atol=1e-9)
        return name, (v, y)

    ones = np.ones_like(u)
    target = p[:, 0]
    both = np.c_[counts.sum(1) - 1, -counts, ones]
    even = np.c_[ones, -ones, -ones, ones]
    one = np.c_[0 * ones, -ones * 0.5, -ones * 0.5, ones]
    none = np.c_[-ones, 0 * ones, 0 * ones, ones]
    for name, v in forecasts(x, p):
        if name in ["raw", "mix", "soft"]:
            yield name, v
    for name, co in [("quiet", none), ("single", one), ("even", even), ("balance", both)]:
        yield stretch(name, target, co)
    for name, t in [("balanceUp", np.maximum(target, u)), ("balanceRaised", 1.25 * target), ("balanceFlat", 1.5 * u)]:
        yield stretch(name, t, both)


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
                for name, (v, y) in rebalance(a[k], a[k + "_order"]):
                    val[name] = values(b, v, f[split + "_volume_price"])
                    events[name] = np.c_[losses(trade.astype(float), y[:, 0]), losses(streak.astype(float), y[:, 1])]
                    print(k, name, int(val[name][:, -1].sum()))
                for ref in ("raw", "mix", "balance"):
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlflow.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
