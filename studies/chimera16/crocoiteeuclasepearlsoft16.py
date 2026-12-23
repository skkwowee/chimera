"""Redistribute multi-kill probability without ruling out legal paths."""

import numpy as np
import pandas as pd
from crocoiteeuclasemicanet16 import SIDE
from crocoiteeuclaseopalscore16 import PRICE, labels, load, losses, score
from crocoiteeuclasepearlbank16 import FILE, OUT, SPLITS

MODES = ("raw", "cap", "mix", "half", "odds", "share", "four", "root", "ratio", "soft")


def normalize(x):
    return x / x.sum(1, keepdims=True).clip(min=1e-100)


def forecasts(x, p):
    m = x[:, 2:, :36].sum(2)
    total = m.sum(1)
    u = m[:, 0]
    other = m[:, 1:].sum(1)
    order = normalize(p)
    trade = p[:, 0]
    cap = np.where((u > 0) & (other > 0), np.minimum(trade, total), u)

    def target(t):
        return np.c_[t, normalize(m[:, 1:]) * (total - t)[:, None]]

    def project(a):
        return normalize(np.where(m > 0, a, 0)) * total[:, None]

    def blend(a, w):
        return (1 - w) * m + w * a

    odds = trade * other / (np.maximum(1e-100, u * (p[:, 1:].sum(1))))
    boosted = u * odds**0.5
    smooth = trade / (1 + (trade / total.clip(1e-100)) ** 4) ** 0.25
    candidates = dict(
        raw=m,
        cap=target(cap),
        mix=blend(target(cap), 0.75),
        half=blend(target(cap), 0.5),
        odds=blend(target(total * boosted / (boosted + other).clip(1e-100)), 0.95),
        share=blend(target(total * order[:, 0]), 0.95),
        four=blend(project(order), 0.95),
        root=blend(project(np.sqrt(m * p)), 0.95),
        ratio=blend(project(m * p / (m + p).clip(1e-100)), 0.95),
        soft=blend(target(smooth), 0.95),
    )
    for name, y in candidates.items():
        y = np.where(((u > 0) & (other > 0))[:, None], y, m)
        w = np.divide(y, m, out=np.ones_like(m), where=m > 0)
        v = x[:, :2].sum(1) + (x[:, 2:] * w[:, :, None]).sum(1)
        np.testing.assert_allclose(v[:, :36].sum(1), 1, atol=1e-8)
        if name != "cap":
            assert (w > 0).all()
        assert v.min() >= -1e-12
        yield name, (v, y)


def values(b, v, table):
    death = b["y"].any(2).astype(float)
    count = death.reshape(-1, 2, 5).sum(2).astype(int) @ np.array([6, 1])
    price = (v[:, :36] * table).sum(1)
    delta = v[:, 36:] - death
    obs = v[np.arange(len(v)), count]
    return np.c_[losses(b["win"], price), (delta**2).sum(1), (delta @ SIDE) ** 2, -np.log(obs.clip(1e-12)), obs <= 0]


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
                for name, (v, y) in forecasts(a[k], a[k + "_order"]):
                    val[name] = values(b, v, f[split + "_volume_price"])
                    events[name] = np.c_[losses(trade.astype(float), y[:, 0]), losses(streak.astype(float), y[:, 1])]
                    print(k, name, int(val[name][:, -1].sum()))
                for ref in ("raw", "cap", "mix"):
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
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepearlsoft.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
