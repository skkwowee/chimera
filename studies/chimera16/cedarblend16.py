"""Compare reachable CT coverage at the opening and later site support.

Score the development-selected Link_double at ten seconds. Thereafter
use CT presence adjustments, with and without the pressure correction.
Use the same feasible bounds for every T-win estimate. Bootstrap whole
series conditional on predictions. Intervals omit selection uncertainty.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK
from oaknet16 import SPLITS
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(d, s, policy, rows):
    with np.load(OUT / f"birchblend-{s}-{policy}-local.npz") as f:
        r = f["r"]
        base = f["both"]
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    first = frame.seconds.to_numpy() == 10

    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        mass = f["relay_none"] @ LINK

    def clip(a):
        return np.clip(a, mass[:, 3], 1 - mass[:, 2])

    with np.load(OUT / f"cedarstart-adjust-{s}-local.npz") as f:
        np.testing.assert_array_equal(r[first], f["r"])
        delta = np.zeros(len(r))
        delta[first] = f["double"]
        start = clip(base + 4 * base * (1 - base) * delta)
    with np.load(OUT / f"cedarflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        patch = f["gate_patch"]
        body = f["gate_body"]
        rot = f["gate_rotated"]
    with np.load(OUT / f"cedarroute-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        shift = f["step_defense"]
        neutral = -0.05 * (f["neutral"] - f["base"])[:, 5:].sum(1)
        peer = -0.05 * (f["other"] - f["base"])[:, 5:].sum(1)
        attack = f["step_attack"]
    bank = dict(birch=base, open=start)
    for k, v in dict(
        cover=base + shift,
        patch=patch,
        both=patch + shift,
        body=body + shift,
        rot=rot + shift,
        neutral=patch + neutral,
        peer=patch + peer,
        all=patch + shift + attack,
        small=patch + 0.5 * shift,
    ).items():
        bank[k] = np.where(first, start, clip(v))
    bank["half"] = 0.5 * (bank["both"] + base)
    w = weights(frame) if policy == "review" else np.ones(len(frame)) / len(frame)
    scores = {k: metrics(y, v) for k, v in bank.items()}
    core = [("birch", "both"), ("cover", "both"), ("open", "both"), ("patch", "both")]
    for label, mask in dict(
        total=r >= 0,
        close=abs(base - 0.5) < 0.1,
        early=first,
        rest=~first,
        without_mirage=frame["map"].to_numpy() != "mirage",
    ).items():
        pairs = core if label in ("total", "without_mirage") else [("birch", "both")]
        if label == "total":
            pairs = (
                pairs
                + [("birch", k) for k in bank if k not in ("birch", "both")]
                + [(k, "both") for k in ("neutral", "peer", "rot", "body", "all", "half")]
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
    np.savez(OUT / f"cedarblend-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(d, s, policy, rows)
    pd.DataFrame(rows).to_csv(OUT / "cedarblend.csv", index=False, float_format="%.10f")
