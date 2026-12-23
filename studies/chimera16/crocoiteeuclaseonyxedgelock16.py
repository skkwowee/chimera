"""Preserve trade and individual death accounting through a count tilt."""

import numpy as np
import pandas as pd
from crocoiteeuclaseonyxedgealert16 import margin, tilt
from crocoiteeuclaseonyxedgeprice16 import (
    BASE,
    FILE,
    OUT,
    PRICE,
    SPLITS,
    compile_process,
    forecasts,
    graph,
    labels,
    load,
    losses,
    partition,
    score,
    values,
)


def constrained(cells, target, split):
    groups = np.array([0, 0, 1, 0, 0, 0]) if split == "trade" else np.arange(6)
    pm = cells[:, :, :, 0]
    g = np.eye(groups.max() + 1)[groups]
    base = np.einsum("nkc,kg->ngc", pm, g)
    mass = base.sum(2)
    lo = np.full(len(pm), -15.0)
    hi = -lo
    for _ in range(26):
        mid = (lo + hi) / 2
        w = np.exp(mid[:, None] * margin)
        z = np.einsum("ngc,nc->ng", base, w)
        scale = np.divide(mass, z, out=np.ones_like(z), where=z > 0)
        pred = np.einsum("ngc,nc,ng->nc", base, w, scale) @ margin
        low = pred < target
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    v = np.einsum("nkci,nc,nk->nki", cells, w, scale[:, groups])
    h = np.einsum("ngc,nc,ng->nc", base, w, scale)
    np.testing.assert_allclose(h.sum(1), 1, atol=1e-7)
    print(split, np.sum(np.abs(h @ margin - target) > 0.0001))
    return np.c_[h, v[:, :, 1:].sum(1)], v[:, 2:, 0]


def main():
    b, z, d, plan = load()
    trade, streak, _, groups, _ = labels(b, z)
    call = compile_process()
    detail = compile_process(by_count=True)
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    with np.load(FILE) as a, np.load(PRICE) as f, np.load(BASE) as prior:
        for split in SPLITS:
            val = {}
            events = {}

            def record(name, v, q, val=val, events=events, split=split):
                val[name] = values(b, v, f[split + "_count_price"])[:, :5]
                events[name] = np.c_[losses(trade.astype(float), q[:, 0]), losses(streak.astype(float), q[:, 1])]

            for mode in ["ordered", "self"]:
                source = prior if mode == "peak" else a
                key = split + "_" + mode
                x, p = partition(source, key, call, roster, parts)
                v, q = next(pair for method, pair in forecasts(x, p) if method == "mix")
                record(mode, v, q)
                if mode == "ordered":
                    target = v[:, :36] @ margin
                    continue
                cells = np.zeros((len(v), 6, 36, 11))
                status = detail(
                    len(v),
                    4,
                    np.ascontiguousarray(source[key + "_rate"].transpose(0, 3, 1, 2), dtype=float),
                    roster,
                    cells,
                )
                if status:
                    raise ValueError(status)
                np.testing.assert_allclose(cells[:, :, :, 0], x[:, :, :36], atol=1e-9)
                np.testing.assert_allclose(cells[:, :, :, 1:].sum(2), x[:, :, 36:], atol=1e-9)
                m = x[:, 2:, :36].sum(2)
                cells[:, 2:] *= np.divide(q, m, out=np.ones_like(m), where=m > 0)[:, :, None, None]
                pm = v[:, :36]
                for kind in ("trade", "all"):
                    vv, qq = constrained(cells, target, kind)
                    np.testing.assert_allclose(qq[:, 0], q[:, 0], atol=1e-8)
                    if kind == "all":
                        np.testing.assert_allclose(qq, q, atol=1e-8)
                    record(kind, vv, qq)
                for weight in [1]:
                    h = tilt(pm, (1 - weight) * (pm @ margin) + weight * target) if weight else pm
                    ratio = np.divide(h, pm, out=np.ones_like(pm), where=pm > 0)
                    death = np.einsum("nkci,nc->ni", cells[:, :, :, 1:], ratio)
                    order = np.einsum("nkc,nc->nk", cells[:, 2:, :, 0], ratio)
                    np.testing.assert_allclose(
                        death.reshape(-1, 2, 5).sum(2) @ np.array([-1, 1]), h @ margin, atol=1e-7
                    )
                    assert np.all(death <= b["alive"] + 1e-7)
                    if not weight:
                        np.testing.assert_allclose(death, v[:, 36:], atol=1e-8)
                        np.testing.assert_allclose(order, q, atol=1e-8)
                    else:
                        record(mode + str(weight), np.c_[h, death], order)
            for ref in ("self1", "self"):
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonyxedgelock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
