"""Compare forecast class, individual player, count and round prices."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlsoft16 import FILE as BANK
from crocoiteeuclasepearlsoft16 import PRICE, labels, losses, score, values
from crocoiteeuclasequartzslope16 import FILE, OUT, SPLITS, classes, load


def main():
    b, z, d, plan = load()
    truth, tie = classes(b, z)
    trade, streak, _, groups, _ = labels(b, z)
    rows = []
    with np.load(FILE) as a, np.load(BANK) as f, np.load(PRICE) as table:
        for split in SPLITS:
            key = split + "_"
            x = f[key + "step"]
            mass = x[:, :, :36].sum(2)
            val = {}
            events = {}
            for k in a:
                if not k.startswith(key):
                    continue
                name = k[len(key) :]
                q = a[k]
                assert not q[mass == 0].any()
                v = (x * (q / mass.clip(1e-100))[:, :, None]).sum(1)
                np.testing.assert_allclose(v[:, :36].sum(1), 1, atol=1e-8)
                val[name] = values(b, v, table[key + "count_price"])[:, :5]
                assert np.isfinite(val[name]).all()
                events[name] = np.c_[
                    losses(trade.astype(float), q[:, 2]),
                    losses(streak.astype(float), q[:, 3]),
                    ((q - truth) ** 2).sum(1),
                    -np.log((q * truth).sum(1).clip(1e-12)),
                ]
                print(split, name, q[~tie, 2:4].sum(0))
            for ref in ["rawplain", "mixplain"]:
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "count",
                    val,
                    ["win", "log", "dead", "swing", "count_log"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"untied": groups["all"]},
                    split,
                    "event",
                    events,
                    ["trade", "trade_log", "streak", "streak_log", "class", "class_log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartztilt.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
