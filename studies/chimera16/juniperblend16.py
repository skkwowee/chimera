"""Earlier damage, inventory changes and integrated fight predictions.

At each development clock combine held differences relative to Linden
Narrow on the T win probability scale. Clip to the original feasible
resolution bounds. Pulse and Wide are the prior-round and current
inventory changes. Both uses each without refitting. Variants check
strength, timing and assignment and how far conditional networks
move the result. Raw flips are clock counts. Review reweights within
each scope. All models are exploratory, intervals hold predictions
fixed and exclude the extensive selection on these series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from junipernet16 import SPLITS
from larchearly16 import LINK
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(rows, d, s, policy):
    with np.load(OUT / f"lindenblend-{s}-{policy}-local.npz") as f:
        r = f["r"]
        narrow = f["narrow"]
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        flow = f["relay_none"] @ LINK

    def clip(a):
        return np.clip(a, flow[:, 3], 1 - flow[:, 2])

    def load(key):
        with np.load(OUT / f"juniper{key}-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_allclose(narrow, f["narrow"])
            return dict(f)

    a, b = load("start"), load("flow")

    def add(i, j):
        return clip(a[i] + b[j] - narrow)

    bank = dict(
        narrow=narrow,
        tempo=a["opening"],
        pulse=a["pulse_busy"],
        wide=b["wide"],
        exchange=b["exchange"],
        both=add("pulse_busy", "wide"),
        pooled=add("robust_cover", "wide"),
        plain=add("opening", "wide"),
        stale=add("pulse_stale", "wide"),
        skip=add("pulse_skip", "wide"),
        club=add("pulse_club", "wide"),
        group=add("pulse_together", "wide"),
        ct=add("pulse_ct_busy", "wide"),
        low=add("robust_low", "wide"),
        half=add("robust_half", "wide"),
        cap=add("robust_cap5", "wide"),
        decay=add("robust_responsive", "wide"),
        cheap=add("pulse_busy", "mix_band"),
        guns=add("pulse_busy", "skip_weak"),
        earlier=add("pulse_busy", "late_band"),
        peer=add("pulse_busy", "mix_peer"),
        mix=add("pulse_busy", "mix"),
        pair=add("pulse_busy", "exchange"),
    )
    core = bank["both"]
    bank["cautious"] = 0.5 * (core + bank["pulse"])
    bank["soft"] = clip(narrow + 4 * narrow * (1 - narrow) * (core - narrow))
    with np.load(OUT / f"juniperscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        for key in ("inventory", "turn", "both", "mixed", "all", "tempo", "reply_pool", "half"):
            bank["price_" + key] = clip(core + 0.25 * (f[key] - f["birch"]))
        v = np.array([0.0, 1.0, -1.0])
        bank["bridge"] = clip(core + 0.025 * ((f["damage_path"] - f["outside"]) @ v))
    # Post-inspection sensitivity to systematic T underprediction.
    # Fixed intercept shifts keep the direction of each tactical change.
    for k, v in [("both", core), ("soft", bank["soft"]), ("narrow", narrow)]:
        for suffix, c in [("down", -0.01), ("small", 0.005), ("center", 0.01), ("large", 0.015)]:
            bank[k + "_" + suffix] = clip(v + 4 * v * (1 - v) * c)
    rd = frame["round"].to_numpy()
    book = {k: metrics(y, v) for k, v in bank.items()}
    core = [
        ("narrow", "both"),
        ("narrow", "pooled"),
        ("narrow", "cautious"),
        ("narrow", "soft"),
        ("narrow", "soft_center"),
        ("narrow_center", "soft_center"),
        ("narrow", "pulse"),
        ("wide", "both"),
        ("pulse", "both"),
    ]
    samples = dict(
        all=r >= 0,
        opening=frame.seconds.to_numpy() == 10,
        first=rd <= 12,
        prefix=rd <= 14,
        late=(rd >= 13) & (rd <= 24),
        tail=(rd >= 19) & (rd <= 24),
        overtime=rd > 24,
        close=abs(narrow - 0.5) < 0.1,
        extreme=abs(narrow - 0.5) > 0.35,
        other_maps=~frame["map"].isin(["mirage", "ancient"]).to_numpy(),
    )
    for name, use in samples.items():
        tests = core
        if name == "all":
            tests = core + [("both", k) for k in bank if k not in ("narrow", "pulse", "wide", "both")]
        if frame.series[use].nunique() >= 2:
            checks(rows, s, frame, name, book, tests, use, policy)
    if s == "strict":
        for name in frame["map"].unique():
            mask = frame["map"].to_numpy() == name
            if frame.series[mask].nunique() > 1:
                checks(rows, s, frame, name, book, core[:5], mask, policy)
            checks(rows, s, frame, "omit_" + name, book, core[:5], ~mask, policy)
    w = weights(frame) if policy == "review" else np.ones(len(r)) / len(r)
    for k, p in bank.items():
        changed = (p >= 0.5) != (narrow >= 0.5)
        ece = np.abs(np.bincount(np.minimum(9, (10 * p).astype(int)), w * (y - p))).sum()
        rows.append(
            dict(
                split=s,
                policy=policy,
                model=k,
                scope="calibration",
                task="ece10",
                n=len(r),
                score=ece,
                mean=w @ p,
                observed=w @ y,
                flips=changed.sum(),
                right=((p[changed] >= 0.5) == y[changed]).sum(),
            )
        )
    np.savez(OUT / f"juniperblend-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "juniperblend.csv", index=False, float_format="%.10f")
