"""Count-constrained projection minimizing Bernoulli KL to donor marginals."""

import numpy as np
import pandas as pd
from crocoiteeuclasezinciteproject16 import (
    FILE,
    OUT,
    PRIOR,
    SPLITS,
    compile_process,
    forecasts,
    graph,
    load,
    partition,
    project,
    score,
)
from scipy.special import expit, logit


def odds(p, pm, live):
    result = np.zeros_like(p)
    grid = np.indices((6, 6)).reshape(2, -1).T
    for side in range(2):
        capacity = pm @ (grid[:, side, None] >= np.arange(1, 6)).astype(float)
        alive = live[:, 5 * side : 5 * side + 5]
        for k in range(1, 6):
            rows = np.flatnonzero(alive.sum(1) == k)
            if not len(rows):
                continue
            ix = rows[:, None]
            cols = np.where(alive[rows])[1].reshape(-1, k) + 5 * side
            rank = np.argsort(-p[ix, cols], axis=1, kind="stable")
            ids = np.take_along_axis(cols, rank, axis=1)
            raw = logit(p[ix, ids].clip(1e-13, 1 - 1e-13))
            limit = capacity[rows, :k]
            blocks = {}
            for lo in range(k):
                for hi in range(lo, k):
                    target = limit[:, lo : hi + 1].sum(1)
                    left = np.full(len(rows), -70.0)
                    right = -left
                    for _ in range(38):
                        mid = (left + right) * 0.5
                        large = expit(raw[:, lo : hi + 1] - mid[:, None]).sum(1) > target
                        left = np.where(large, mid, left)
                        right = np.where(large, right, mid)
                    blocks[lo, hi] = mid
            shift = np.stack(
                [
                    np.minimum.reduce([np.maximum.reduce([blocks[l, h] for h in range(j, k)]) for l in range(j + 1)])
                    for j in range(k)
                ],
                1,
            )
            q = expit(raw - shift)
            assert (np.diff(q, axis=1) <= 1e-7).all()
            assert (q.cumsum(1) <= limit.cumsum(1) + 1e-7).all()
            np.testing.assert_allclose(q.sum(1), limit.sum(1), atol=1e-7)
            result[ix, ids] = q
    return result


def main():
    b, z, d, plan = load()
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    truth = b["y"].any(2)
    rows = []
    with np.load(PRIOR) as old, np.load(FILE) as fresh:
        for split in SPLITS:
            bank = {}
            for mode in ("pad", "instant"):
                x, p = partition(old if mode == "pad" else fresh, split + "_" + mode, call, roster, parts)
                bank[mode] = next(pair for method, pair in forecasts(x, p) if method == "mix")[0]
            pm = bank["pad"][:, :36]
            orig = bank["pad"][:, 36:]
            donor = bank["instant"][:, 36:]
            target = odds(donor, pm, b["alive"])
            euclid = project(donor, pm, b["alive"])
            val = {}
            for mode, x in dict(pad=orig, odds=target, euclid=euclid, half=(target + orig) * 0.5).items():
                log = -(truth * np.log(x.clip(1e-10)) + (~truth) * np.log((1 - x).clip(1e-10))).sum(1)
                val[mode] = np.c_[((x - truth) ** 2).sum(1), log]
            for ref in ("pad", "euclid"):
                score(rows, d, {"all": plan["all"]}, split, "fixed", val, ["dead", "player_log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezinciteodds.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
