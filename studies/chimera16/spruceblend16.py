"""Combining CT spacing, late buys and the forecast of a second exchange.

Paired compares Sprucestart Time_linear plus Spruceflow Positive against
Mapleblend Both. Adjusted substitutes Normalized, devised after examining
the map results. Inspect map and phase sensitivity and calibration. GPU
deltas compare with alternative through-pause price laws and direct or
marginal forecasts. No realized exchange enters these predictions.
Center discounts the probability by up to .01 toward CT after inspecting
calibration, reversing the direction of the Juniper centering. Balanced
uses half this offset. Cold uses it only in the clock policy.
Development only. All comparisons condition on model selection and fits.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from order16 import weights
from shoalscore16 import checks
from sprucenet16 import SPLITS, path
from yarncheck16 import metrics


def run(rows, d, s, policy):
    with np.load(OUT / f"mapleblend-{s}-{policy}-local.npz") as h:
        r = h["r"]
        base = h["both"]
    f = d.iloc[r].reset_index(drop=True)
    y = f.win.to_numpy()
    rd = f["round"].to_numpy()

    def get(file):
        with np.load(file) as h:
            np.testing.assert_array_equal(r, h["r"])
            return dict(h)

    flow = get(OUT / f"yarnflow-{s}-{policy}-local.npz")["relay_none"] @ LINK

    def clip(q):
        return q.clip(flow[:, 3], 1 - flow[:, 2])

    a, b = [get(OUT / f"spruce{name}-{s}-{policy}-local.npz") for name in ("start", "flow")]
    for m in (a, b):
        np.testing.assert_allclose(m["both"], base)

    def add(t="time_linear", v="positive"):
        return clip(a[t] + b[v] - base)

    bank = dict(
        both=base,
        linear=a["time_linear"],
        positive=b["positive"],
        normalized=b["normalized"],
        paired=add(),
        adjusted=add(v="normalized"),
        contest=add(v="contest"),
        geometry=add(v="geometry"),
        spread=add(v="spread"),
        lag=add(v="lag"),
        wrong=add(v="wrong_side"),
        same=add(v="mean"),
    )
    for k in ("freeze", "time_draw", "freeze_dp", "linear_all", "linear_stable", "linear_lag"):
        bank[k] = add(t=k, v="normalized")
    p = bank["adjusted"]
    bank["half"] = 0.5 * (bank["linear"] + p)
    bank["soft"] = clip(base + 4 * base * (1 - base) * (p - base))
    bank["capped"] = clip(base + (p - base).clip(-0.05, 0.05))
    bank["center"] = clip(p - 0.04 * p * (1 - p))
    bank["balanced"] = clip(p - 0.02 * p * (1 - p))
    bank["cold"] = bank["center"] if policy == "clock" else p
    z = get(OUT / f"spruceprice-{s}-local.npz")
    for ref in [k for k in z if k not in ("reply", "r")]:
        change = z["reply"] - z[ref]
        bank["price_" + ref] = clip(p + change[:, 0])
        bank["alive_" + ref] = clip(p + 0.12 * (change[:, 1] - change[:, 2]))

    def price(key):
        with np.load(path(s, key)) as h:
            np.testing.assert_array_equal(h["r"], r)
            return h["direct"] @ WIN, h["chain"].sum(1) @ WIN

    direct, chain = price("reply")
    for k in ["flat", "pose"] + (["solo", "team", "blank", "quiet", "wrong", "still"] if s == "strict" else []):
        x, y2 = price(k)
        bank["net_" + k] = clip(p + 0.25 * (direct - x))
        bank["chain_" + k] = clip(p + 0.25 * (chain - y2))
    book = {k: metrics(y, q) for k, q in bank.items()}
    core = [("both", k) for k in ("linear", "positive", "paired", "normalized", "adjusted", "center")] + [
        ("linear", "adjusted"),
        ("normalized", "adjusted"),
        ("paired", "adjusted"),
    ]
    samples = dict(
        all=r >= 0,
        first=rd <= 12,
        switch=(rd >= 13) & (rd <= 18),
        tail=(rd >= 19) & (rd <= 24),
        opening=f.seconds.to_numpy() == 10,
        close=abs(base - 0.5) < 0.10,
        expensive=abs(bank["linear"] - base) > 1e-6,
        altered=abs(p - base) > 1e-6,
        other=~f["map"].isin(["dust2", "inferno"]).to_numpy(),
    )
    if s == "strict":
        for name in f["map"].unique():
            samples[name] = f["map"].to_numpy() == name
            samples["omit_" + name] = ~samples[name]
    for name, mask in samples.items():
        tests = core
        if name == "all":
            tests = core + [
                ("adjusted", k)
                for k in bank
                if k not in ("both", "linear", "positive", "normalized", "paired", "adjusted")
            ]
        if f.series[mask].nunique() >= 2:
            checks(rows, s, f, name, book, tests, mask, policy)
    w = weights(f) if policy == "review" else np.ones(len(f)) / len(f)
    for k, q in bank.items():
        flip = (base >= 0.5) != (q >= 0.5)
        ece = np.abs(np.bincount(np.minimum(9, (q * 10).astype(int)), w * (y - q))).sum()
        rows.append(
            dict(
                split=s,
                policy=policy,
                scope="calibration",
                model=k,
                task="ece10",
                n=len(r),
                score=ece,
                mean=w @ q,
                observed=w @ y,
                flips=flip.sum(),
                right=((q[flip] >= 0.5) == y[flip]).sum(),
            )
        )
    np.savez(OUT / f"spruceblend-{s}-{policy}-local.npz", r=r, **bank)
    print(s, policy, flush=True)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "spruceblend.csv", index=False, float_format="%.10f")
