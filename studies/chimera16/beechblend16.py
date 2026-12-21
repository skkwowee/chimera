"""Pair earlier individual starts with estimated route lengths.

Simple uses the augmented_only_simple ridge change and Race on
Spruceblend Center. Rich substitutes Main_prefix. Compare controls,
strict map omissions and projected changes using only held predictions.
The winner and price tests never consume realized fights. Whole-series
intervals condition on the selected forecasts. Development only.
"""

import numpy as np
import pandas as pd
from beechnet16 import SPLITS
from history16 import OUT, development
from larchearly16 import LINK, WIN
from order16 import weights
from shoalscore16 import checks
from wakenet16 import path as wake
from yarncheck16 import metrics


def run(rows, d, s, policy):
    with np.load(OUT / f"spruceblend-{s}-{policy}-local.npz") as h:
        r = h["r"]
        base = h["center"]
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

    a, b = [get(OUT / f"beech{name}-{s}-{policy}-local.npz") for name in ("start", "flow")]
    for m in (a, b):
        np.testing.assert_allclose(m["center"], base)

    def add(t="augmented_only_simple", v="race"):
        return clip(a[t] + b[v] - base)

    bank = dict(
        center=base,
        economy=a["augmented_only_simple"],
        routes=b["race"],
        simple=add(),
        rich=add("main_prefix"),
        combo=add("combo"),
        raw=add("together"),
    )
    for k in (
        "augmented_only_dead",
        "augmented_only_swap",
        "augmented_together",
        "augmented_old_combo",
        "augmented_wrong_combo",
        "main_gear",
    ):
        bank[k] = add(t=k)
    for k in (
        "strong",
        "strong_even",
        "taper",
        "short",
        "earlier",
        "wrong_enemy",
        "wrong_ally",
        "trusted",
        "geometry",
        "geometry_residual",
    ):
        bank[k] = add(v=k)
    p = bank["simple"]
    bank["pool"] = 0.5 * (p + bank["rich"])
    bank["plain"] = 0.5 * (p + bank["combo"])
    bank["soft"] = clip(base + 4 * base * (1 - base) * (p - base))
    bank["cap"] = clip(base + (p - base).clip(-0.08, 0.08))
    # Estimate the winner impact of changing the reply and survival
    # forecasts while keeping prices for all 29 branches unchanged.
    z = get(OUT / f"beechscore-{s}-local.npz")
    with np.load(wake(s, "joint")) as h:
        np.testing.assert_array_equal(r, h["r"])
        prices = h["byfight"] @ WIN
    for k in ("direct", "duel", "birch") + (
        ("pose", "wrong", "quiet", "team", "lag", "still", "blank") if s == "strict" else ()
    ):
        bank["via_" + k] = clip(p + 0.25 * ((z["full"] - z[k]) * prices).sum(1))
    a2 = get(OUT / f"beechpay-{s}-local.npz")
    for left, right in (
        ("state", "first"),
        ("first", "fight"),
        ("fight", "repeat"),
        ("repeat", "lethal"),
        ("first", "lethal"),
        ("repeat_direct", "repeat"),
        ("repeat_duel", "repeat"),
    ):
        bank[right + "_vs_" + left] = clip(p + a2[right] - a2[left])
    book = {k: metrics(y, q) for k, q in bank.items()}
    core = [("center", k) for k in ("economy", "routes", "simple", "rich", "combo")] + [
        ("economy", "simple"),
        ("routes", "simple"),
        ("rich", "simple"),
        ("combo", "simple"),
    ]
    samples = dict(
        all=r >= 0,
        first=rd <= 12,
        switch=(rd >= 13) & (rd <= 18),
        tail=(rd >= 19) & (rd <= 24),
        opening=f.seconds.to_numpy() == 10,
        close=abs(base - 0.5) < 0.10,
        economy=abs(bank["economy"] - base) > 1e-6,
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
                ("simple", k) for k in bank if k not in ("center", "economy", "routes", "rich", "simple", "combo")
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
    np.savez(OUT / f"beechblend-{s}-{policy}-local.npz", r=r, **bank)
    print(s, policy, flush=True)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "beechblend.csv", index=False, float_format="%.10f")
