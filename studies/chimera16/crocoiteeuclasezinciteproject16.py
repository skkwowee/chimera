"""Project player probabilities onto the feasible set for a fixed count law."""

import numpy as np
import pandas as pd
from crocoiteeuclaseazuritejoint16 import FILE as PRIOR
from crocoiteeuclaseonyxedgeprice16 import (
    OUT,
    PRICE,
    SPLITS,
    compile_process,
    forecasts,
    graph,
    load,
    partition,
    score,
    values,
)
from crocoiteeuclasezincitefinal16 import FILE


def isotonic(x):
    # Min-max formula for the nonincreasing least-squares fit on <=5 values.
    size = x.shape[1]
    return np.stack(
        [
            np.minimum.reduce(
                [np.maximum.reduce([x[:, lo : hi + 1].mean(1) for hi in range(j, size)]) for lo in range(j + 1)]
            )
            for j in range(size)
        ],
        1,
    )


def project(p, pm, live):
    q = np.zeros_like(p)
    grid = np.indices((6, 6)).reshape(2, -1).T
    for team in range(2):
        tail = pm @ (grid[:, team, None] >= np.arange(1, 6)).astype(float)
        sl = slice(team * 5, team * 5 + 5)
        mask = live[:, sl]
        for k in range(1, 6):
            rows = np.flatnonzero(mask.sum(1) == k)
            if not len(rows):
                continue
            ix = rows[:, None]
            cols = np.where(mask[rows])[1].reshape(-1, k) + 5 * team
            rank = np.argsort(-p[ix, cols], axis=1, kind="stable")
            sorted_cols = np.take_along_axis(cols, rank, axis=1)
            raw = p[ix, sorted_cols]
            z = raw - isotonic(raw - tail[rows, :k])
            assert (np.diff(z, axis=1) <= 1e-7).all()
            assert (z.cumsum(1) <= tail[rows, :k].cumsum(1) + 1e-7).all()
            q[ix, sorted_cols] = z
        np.testing.assert_allclose(q[:, sl].sum(1), tail.sum(1), atol=1e-7)
    assert (q >= -1e-7).all() and (q <= live + 1e-7).all()
    return q


def main():
    b, z, d, plan = load()
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    truth = b["y"].any(2)
    rows = []
    with np.load(PRIOR) as old, np.load(FILE) as fresh, np.load(PRICE) as f:
        for split in SPLITS:
            bank = {}
            for mode in ("pad", "forward", "short", "instant", "brake", "mix"):
                key = split + "_" + mode
                x, p = partition(old if mode == "pad" else fresh, key, call, roster, parts)
                v, q = next(pair for method, pair in forecasts(x, p) if method == "mix")
                bank[mode] = v
                np.testing.assert_allclose(project(v[:, 36:], v[:, :36], b["alive"]), v[:, 36:], atol=1e-7)
            for anchor in ("pad", "forward"):
                val = {}
                pm = bank[anchor][:, :36]
                for mode, v in bank.items():
                    death = project(v[:, 36:], pm, b["alive"])
                    for label, x in [(mode, death), (mode + "half", (bank[anchor][:, 36:] + death) / 2)]:
                        vals = values(b, np.c_[pm, x], f[split + "_count_price"])
                        log = -(truth * np.log(x.clip(1e-10)) + (~truth) * np.log((1 - x).clip(1e-10))).sum(1)
                        val[label] = np.c_[vals[:, 0], vals[:, 2], vals[:, 3], log]
                for v in val.values():
                    np.testing.assert_allclose(v[:, [0, 2]], val[anchor][:, [0, 2]], atol=1e-7)
                score(
                    rows,
                    d,
                    {"all": plan["all"]},
                    split,
                    "fixed_" + anchor,
                    val,
                    ["win", "dead", "margin", "player_log"],
                    anchor,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezinciteproject.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
