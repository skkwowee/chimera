"""Joint held scoring for opening site coverage and later pressure.

Apply the complementary-site correction at 10s and Birchflow's pressure
rule elsewhere. Also compare adding both at ten seconds and a doubled
opening coefficient. All winner forecasts are constrained by the same
feasible lower and upper limits. Diagnostics include flat versus review
weights, calibration, close calls and map omission. No updates are fit
on these outcomes. All comparisons are exploratory after related
development searches. Intervals use the series as sampling unit.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from oaknet16 import SPLITS
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(d, s, policy, rows):
    with np.load(OUT / f"zephyrblend-{s}-{policy}-local.npz") as f:
        r = f["r"]
        base = f["double"]
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    first = frame.seconds.to_numpy() == 10
    with np.load(OUT / f"birchflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(f["double"], base)
        variants = {k: f[k] for k in ("bold", "more_area", "team", "prior_only", "reverse", "static")}
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        mass = f["relay_none"] @ LINK
        raw = f["relay_none"] @ WIN

    def clip(a):
        return np.clip(a, mass[:, 3], 1 - mass[:, 2])

    delta = np.zeros(len(r))
    with np.load(OUT / "birchstart-adjust-local.npz") as f:
        a = np.searchsorted(f["r"], r[first])
        np.testing.assert_array_equal(f["r"][a], r[first])
        np.testing.assert_allclose(f["member"].sum(1), f["delta"], atol=1e-7)
        step = raw[first] + f["double"][a]
        delta[first] = f["delta"][a]
    start = base.copy()
    start[first] = step
    np.testing.assert_allclose(clip(start), base, atol=1e-7)
    flow = variants["bold"]
    begin = clip(start + delta)
    bank = dict(zephyr=base, open=begin, flow=flow, all=clip(flow + delta))
    for k, v in variants.items():
        bank["both" if k == "bold" else k] = np.where(first, begin, v)
    bank["twice"] = np.where(first, clip(start + 2 * delta), flow)
    bank["half"] = 0.5 * (bank["both"] + base)
    w = weights(frame) if policy == "review" else np.ones(len(frame)) / len(frame)
    scores = {k: metrics(y, v) for k, v in bank.items()}
    core = [("zephyr", "both"), ("flow", "both"), ("open", "both"), ("both", "twice")]
    for label, mask in dict(
        total=r >= 0,
        close=abs(base - 0.5) < 0.1,
        early=first,
        rest=~first,
        without_mirage=frame["map"].to_numpy() != "mirage",
    ).items():
        pairs = core if label in ("total", "without_mirage") else [("zephyr", "both")]
        if label == "total":
            pairs = (
                pairs
                + [("zephyr", k) for k in bank if k not in ("zephyr", "both")]
                + [(k, "both") for k in ("reverse", "prior_only", "team", "static", "all", "half")]
            )
        checks(rows, s, frame, label, scores, pairs, mask, policy)
    for k, p in bank.items():
        bins = np.minimum((p * 10).astype(int), 9)
        ece = np.abs(np.bincount(bins, w * (y - p))).sum()
        changed = (p >= 0.5) != (base >= 0.5)
        rows.append(
            dict(
                split=s,
                policy=policy,
                scope="calibration",
                task="ece10",
                model=k,
                n=len(y),
                score=ece,
                flips=changed.sum(),
                correct=((p[changed] >= 0.5) == y[changed]).sum(),
                mean=w @ p,
                observed=w @ y,
                shift=w @ abs(p - base),
            )
        )
    np.savez(OUT / f"birchblend-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(d, s, policy, rows)
    pd.DataFrame(rows).to_csv(OUT / "birchblend.csv", index=False, float_format="%.10f")
