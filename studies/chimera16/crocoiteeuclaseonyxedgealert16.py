"""Check the first directional two-second swing alert in each round."""

import numpy as np
import pandas as pd
from crocoiteeuclaseonyxedgeprice16 import (
    FILE,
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
from crocoitefeedscore16 import first

grid = np.indices((6, 6)).reshape(2, -1).T
margin = grid[:, 1] - grid[:, 0]


def transfer(base, donor, codes):
    g = np.eye(codes.max() + 1)[codes]
    old = base @ g
    new = donor @ g
    ratio = np.divide(new, old, out=np.ones_like(old), where=old > 0)
    v = base * ratio[:, codes]
    return v / v.sum(1, keepdims=True)


def tilt(base, target):
    lo = np.full(len(target), -32.0)
    hi = -lo
    for _ in range(32):
        w = (lo + hi) / 2
        v = base * np.exp(w[:, None] * margin)
        v /= v.sum(1, keepdims=True)
        low = v @ margin < target
        lo = np.where(low, w, lo)
        hi = np.where(low, hi, w)
    np.testing.assert_allclose(v @ margin, target, atol=1e-5)
    return v


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    deaths = b["y"].any(2)
    actual = deaths.reshape(-1, 2, 5).sum(2) @ np.array([-1, 1])
    lag = np.where(deaths, b["lag"], 129)
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    scores = []
    with np.load(FILE) as a, np.load(PRICE) as f:
        for split in SPLITS:
            pm = {}
            for mode in ["self", "ordered"]:
                x, p = partition(a, split + "_" + mode, call, roster, parts)
                v, q = next(pair for method, pair in forecasts(x, p) if method == "mix")
                pm[mode] = v[:, :36]
            for key, codes in dict(direction=np.sign(margin) + 1, margin=margin + 5, total=grid.sum(1)).items():
                pm[key] = transfer(pm["self"], pm["ordered"], codes)
            for j in [0.5, 1]:
                pm["tilt" + str(j)] = tilt(pm["self"], ((1 - j) * pm["self"] + j * pm["ordered"]) @ margin)
            val = {}
            for name, h in pm.items():
                np.testing.assert_allclose(h.sum(1), 1, atol=1e-5)
                probs = h @ np.stack([margin < 0, margin == 0, margin > 0], 1).astype(float)
                truth = np.eye(3)[np.sign(actual) + 1]
                val[name] = np.c_[
                    values(b, np.c_[h, np.zeros_like(deaths)], f[split + "_count_price"])[:, [0, 1, 4]],
                    ((probs - truth) ** 2).sum(1),
                    (h @ margin - actual) ** 2,
                ]
                if name not in ("self", "ordered", "tilt1"):
                    continue
                side = np.where(probs[:, 2] > probs[:, 0], 1, -1)
                risk = probs[:, [0, 2]].max(1)
                lead = np.where(side == 1, lag[:, 5:].min(1), lag[:, :5].min(1))
                for cut in [0.3, 0.5, 0.7]:
                    ix = first(r, t, risk >= cut, risk)
                    if not len(ix):
                        continue
                    hit = ix[actual[ix] * side[ix] > 0]
                    bad = ix[actual[ix] * side[ix] <= 0]
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            cut=cut,
                            eligible=len(ids),
                            calls=len(ix),
                            mean=risk[ix].mean(),
                            hits=len(hit),
                            ties=(actual[ix] == 0).sum(),
                            misses=len(bad),
                            won=((b["win"][ix] > 0.5) == (side[ix] > 0)).mean(),
                            median_first_gain_ms=np.median(lead[hit]) * 1000 / 64 if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and name == "ordered" and cut == 0.5:
                        for j in [hit[0], bad[0]]:
                            print(ids[r[j]], t[j], side[j], risk[j], lag[j], actual[j], b["win"][j])
            score(
                scores,
                d,
                {"all": plan["all"]},
                split,
                "transfer",
                val,
                ["win", "log", "count_log", "direction", "swing"],
                "self",
            )
    for name, items in [("alert", rows), ("transfer", scores)]:
        pd.DataFrame(items).to_csv(OUT / ("crocoiteeuclaseonyxedge" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
