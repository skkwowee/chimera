"""Orthogonal decomposition of ten-player death Brier. Changes within
each side may cancel when converting survival to a team advantage."""

import numpy as np
import pandas as pd
from crocoiteeuclaseberylgatejoint16 import FILE, MODES, OUT, SPLITS
from crocoiteeuclasepearlbank16 import compile_process, graph, partition
from crocoiteeuclasepearlsoft16 import forecasts, load, score


def decompose(resid):
    d = resid.reshape(-1, 2, 5)
    within = ((d - d.mean(2, keepdims=True)) ** 2).sum((1, 2))
    count = d.sum(2)
    margin = (count[:, 0] - count[:, 1]) ** 2 / 10
    volume = count.sum(1) ** 2 / 10
    total = (resid**2).sum(1)
    np.testing.assert_allclose(within + margin + volume, total, atol=1e-12)
    return np.c_[total, within, margin, volume]


def main():
    b, z, d, plan = load()
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            val = {}
            for mode in MODES:
                x, p = partition(a, split + "_" + mode, call, roster, parts)
                v = next(v for method, (v, q) in forecasts(x, p) if method == "mix")
                val[mode] = decompose(v[:, 36:] - b["y"].any(2))
            score(rows, d, {"all": plan["all"]}, split, "death", val, ["total", "within", "margin", "volume"], "pad")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseberylgatedecompose.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
