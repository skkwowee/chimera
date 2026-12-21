"""How far do previous rounds and current-player link changes transfer?

Both combines the simpler all-link recency correction with the short
post-halftime route shift. Spatial uses both position-sensitive terms.
Alternative forecasts keep one term fixed. Test one quarter changes
of the direct and marginalized GPU estimates, as well as the sign of
the integrated personal damage forecasts. Pooled is a scalar T-win
estimate only. All changes remain inside existing resolution bounds.
Flip counts are unweighted. Review weights are recomputed per scope.
All comparisons are exploratory development tests with fixed-prediction
whole-series intervals excluding training and selection uncertainty.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from maplenet16 import SPLITS, path
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(rows, d, s, policy):
    with np.load(OUT / f"juniperblend-{s}-{policy}-local.npz") as f:
        r = f["r"]
        soft_center = f["soft_center"]
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        flow = f["relay_none"] @ LINK

    def clip(a):
        return np.clip(a, flow[:, 3], 1 - flow[:, 2])

    def load(key):
        with np.load(OUT / f"maple{key}-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_allclose(soft_center, f["soft_center"])
            return dict(f)

    a, b = load("start"), load("flow")

    def add(i, j):
        return clip(a[i] + b[j] - soft_center)

    bank = dict(
        soft_center=soft_center,
        recency=a["every_boost"],
        weight=a["delta_every"],
        route=b["route"],
        both=add("every_boost", "route"),
        spatial=add("delta_every", "route"),
        swapped=add("every_swap", "route"),
        score=add("every_boost", "score"),
        clock=add("every_boost", "time_full"),
        earlier=add("every_boost", "first"),
        peer=add("every_boost", "peers"),
        history=add("soft_recent", "route"),
        longer=add("every_boost", "all_second"),
        half=add("every_boost", "discount"),
        pulse=add("gap_shift_blend", "route"),
        orientation=add("every_boost", "reprice_route"),
        simple=add("every_boost", "no_path"),
        strength=add("every_score", "route"),
        proximity=add("every_gap", "route"),
    )
    both = bank["both"]
    bank["pooled"] = 0.5 * (both + bank["spatial"])
    rd = frame["round"].to_numpy()
    bank["regular"] = np.where(rd <= 18, both, soft_center)
    bank["soft"] = clip(soft_center + 4 * soft_center * (1 - soft_center) * (both - soft_center))
    bank["capped"] = clip(soft_center + (both - soft_center).clip(-0.06, 0.06))
    nets = {}
    for name in ["links", "blank", "implicit"] + (
        ["wrong", "team", "still", "quiet", "alone", "pure"] if s == "strict" else []
    ):
        with np.load(path(s, name)) as f:
            np.testing.assert_array_equal(r, f["r"])
            nets[name] = f["direct"] @ WIN
            if name != "pure":
                nets[name + "_chain"] = f["chain"].sum(1) @ WIN
    for k, x in nets.items():
        if k.startswith("links"):
            continue
        ref = "links_chain" if k.endswith("_chain") else "links"
        bank["over_" + k] = clip(both + 0.25 * (nets[ref] - x))
    with np.load(OUT / f"maplelinks-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        sign = np.where(np.arange(50) < 25, 1.0, -1.0)
        moves = (f["after"] - f["before"]).sum(1) @ sign
        bank["shift"] = clip(both + 0.05 * moves)
        p = f["links"][..., :10].reshape(len(r), 10, 2, 2, 5).sum(3).astype(float)
        # How many players may hit a single opponent? Use a pairwise
        # product as a concentration feature without interpreting it
        # as a probability of independent shots.
        sent = p[:, :, 0].reshape(len(r), 2, 5, 5)
        intensity = (sent.sum(2) ** 2 - (sent**2).sum(2)).sum(2) / 2
        bank["stack"] = clip(both + 0.1 * (intensity[:, 0] - intensity[:, 1]))
    book = {k: metrics(y, v) for k, v in bank.items()}
    core = [
        ("soft_center", "both"),
        ("soft_center", "spatial"),
        ("soft_center", "regular"),
        ("soft_center", "pooled"),
        ("soft_center", "soft"),
        ("recency", "both"),
        ("route", "both"),
    ]
    samples = dict(
        all=r >= 0,
        opening=frame.seconds.to_numpy() == 10,
        first=rd <= 12,
        prefix=rd <= 14,
        switch=(rd >= 13) & (rd <= 16),
        late=(rd >= 13) & (rd <= 24),
        tail=(rd >= 19) & (rd <= 24),
        overtime=rd > 24,
        close=abs(soft_center - 0.5) < 0.1,
        extreme=abs(soft_center - 0.5) > 0.35,
        other_maps=~frame["map"].isin(["mirage", "ancient"]).to_numpy(),
    )
    for name, use in samples.items():
        tests = core
        if name == "all":
            tests = core + [("both", k) for k in bank if k not in ("soft_center", "route", "recency", "both")]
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
        changed = (p >= 0.5) != (soft_center >= 0.5)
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
    np.savez(OUT / f"mapleblend-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "mapleblend.csv", index=False, float_format="%.10f")
