"""Price timing objectives under identical trajectory rules."""

import numpy as np
import pandas as pd
from crocoiteeuclasepearlbank16 import compile_process, graph, partition
from crocoiteeuclasepearlsoft16 import PRICE, forecasts, labels, load, losses, score, values
from crocoiteeuclaserubyalert16 import FILE as BASE
from crocoiteeuclaserubyalert16 import OUT, SPLITS
from crocoiteeuclasetopaznet16 import FILE, MODES


def main():
    b, z, d, plan = load()
    trade, streak, _, groups, _ = labels(b, z)
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    with np.load(FILE) as a, np.load(BASE) as prior, np.load(PRICE) as f:
        for split in SPLITS:
            key = split + "_"
            val = {}
            events = {}
            for mode in ["peak", *(m for m in MODES if m != "single")]:
                x, p = partition(prior if mode == "peak" else a, key + mode, call, roster, parts)
                for method, (v, q) in forecasts(x, p):
                    if method not in ("mix", "raw"):
                        continue
                    name = mode + method
                    val[name] = values(b, v, f[key + "count_price"])[:, :5]
                    events[name] = np.c_[losses(trade.astype(float), q[:, 0]), losses(streak.astype(float), q[:, 1])]
            for ref in ("peakmix", "fourmix"):
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "joint",
                    val,
                    ["win", "nll", "dead", "swing", "count_log"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"untied": groups["all"]},
                    split,
                    "event",
                    events,
                    ["trade", "trade_log", "streak", "streak_log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetopazreprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
