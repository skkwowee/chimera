"""Price timing objectives under identical trajectory rules."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatedecompose16 import decompose
from crocoiteeuclaseonyxedgenet16 import FILE, MODES
from crocoiteeuclasepearlbank16 import compile_process, graph, partition
from crocoiteeuclasepearlsoft16 import PRICE, forecasts, labels, load, losses, score, values
from crocoiteeuclaserubyalert16 import FILE as BASE
from crocoiteeuclaserubyalert16 import OUT, SPLITS


def evaluate(file, modes, refs, suffix, prefix="crocoiteeuclaseonyxedge"):
    b, z, d, plan = load()
    trade, streak, _, groups, _ = labels(b, z)
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    with np.load(file) as a, np.load(BASE) as prior, np.load(PRICE) as f:
        for split in SPLITS:
            key = split + "_"
            val = {}
            events = {}
            for mode in ["peak", *modes]:
                x, p = partition(prior if mode == "peak" else a, key + mode, call, roster, parts)
                for method, (v, q) in forecasts(x, p):
                    if method not in ("mix", "raw"):
                        continue
                    name = mode + method
                    res = decompose(v[:, 36:] - b["y"].any(2))
                    val[name] = np.c_[values(b, v, f[key + "count_price"])[:, :5], res[:, 1:]]
                    events[name] = np.c_[losses(trade.astype(float), q[:, 0]), losses(streak.astype(float), q[:, 1])]
            for ref in refs:
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "joint",
                    val,
                    ["win", "nll", "dead", "swing", "count_log", "within", "margin", "volume"],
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
    pd.DataFrame(rows).to_csv(OUT / (prefix + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, ("peakmix", "selfmix"), "price")
