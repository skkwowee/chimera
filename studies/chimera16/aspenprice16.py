"""Do five-second coverage improvements transfer to round prediction?

Start with the attacking-possession adjustment from Aspenflow. Test
incremental CT count shifts, group coverage and casualty corrections
at all 24,968 strict development pauses and overlapping refits. Also
test small shifts from alternative opening forecasts. Price changes
use held probabilities only, keeping 15-second feasible bounds. The
personal-history diagnostics use only earlier rounds at prediction.
All forecasts and intervals exclude any correction for model searches.
"""

import numpy as np
import pandas as pd
from aspennet16 import SPLITS, path
from cedarnet16 import path as prior
from history16 import OUT, development
from larchearly16 import LINK, WIN
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(rows, d, s):
    with np.load(path(s, "direct")) as f:
        r = f["r"]
        band = f["band"][:, :, :4].sum(2)
        state = f["state"]
    with np.load(OUT / f"cedarroute-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        old = f["half"][:, 5:]
    band = band * state[:, :5].sum(1, keepdims=True) * (old > 0)
    with np.load(prior(s, "link")) as f:
        np.testing.assert_array_equal(r, f["r"])
        previous = f["state"]
        value = f["chain"] @ WIN
    with np.load(path(s, "race")) as f:
        np.testing.assert_array_equal(r, f["r"])
        state = 0.5 * (state + f["state"])
        new = f["chain"] @ WIN
    steps = dict(
        count=-0.05 * (band - old).sum(1),
        cover=-0.10 * (state - previous)[:, [0, 1, 3]].sum(1),
        handoff=-0.10 * (state - previous)[:, 3],
        chain=0.25 * (new - value),
    )
    with np.load(OUT / f"aspenjoin-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        steps["first"] = -0.15 * (f["risk"] - f["previous"])
        steps["vacancy"] = 0.10 * (f["vacancy"] - f["risk"])
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    first = frame.seconds.to_numpy() == 10
    for policy in ("clock", "review"):
        with np.load(OUT / f"aspenflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            cedar = f["both"]
            p = f["travel"]
        with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            mass = f["relay_none"] @ LINK

        def clip(a, mass=mass):
            return np.clip(a, mass[:, 3], 1 - mass[:, 2])

        bank = dict(cedar=cedar, travel=p)
        for k, v in steps.items():
            bank[k] = clip(p + v)
        with np.load(OUT / f"aspenstart-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r[first], f["r"])
            np.testing.assert_allclose(cedar[first], f["both"])
            for k in ("current_advantage", "pay_motion", "past_player", "past_rotated"):
                t = p.copy()
                t[first] += f[k]
                bank[k] = clip(t)
        bank["shrink"] = clip(0.98 * p + 0.01)
        bank["stretch"] = clip(1.02 * p - 0.01)
        bank["both"] = clip(bank["current_advantage"] + (~first) * steps["count"])
        w = weights(frame) if policy == "review" else np.ones(len(frame)) / len(frame)
        view = {k: metrics(y, q) for k, q in bank.items()}
        core = [("cedar", "travel"), ("cedar", "both"), ("travel", "both"), ("travel", "count")]
        either = ~frame["map"].isin(["mirage", "ancient"]).to_numpy()
        for name, mask in [
            ("all", r >= 0),
            ("other_maps", either),
            ("close", abs(cedar - 0.5) < 0.1),
            ("opening", first),
            ("later", ~first),
        ]:
            test = core
            if name in ("all", "other_maps"):
                test = core + [("travel", k) for k in bank if k not in ("cedar", "travel", "both", "count")]
            checks(rows, s, frame, name, view, test, mask, policy)
        for k, q in bank.items():
            ece = np.abs(np.bincount(np.minimum(9, (10 * q).astype(int)), w * (y - q))).sum()
            flipped = (q >= 0.5) != (cedar >= 0.5)
            rows.append(
                dict(
                    split=s,
                    policy=policy,
                    scope="calibration",
                    task="ece10",
                    model=k,
                    n=len(r),
                    score=ece,
                    mean=w @ q,
                    observed=w @ y,
                    changed=flipped.sum(),
                    correct=((q[flipped] >= 0.5) == y[flipped]).sum(),
                )
            )
        np.savez(OUT / f"aspenprice-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    d = development()[0]
    rows = []
    for s in SPLITS:
        run(rows, d, s)
    pd.DataFrame(rows).to_csv(OUT / "aspenprice.csv", index=False, float_format="%.10f")
