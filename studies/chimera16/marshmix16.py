"""Assign the gain in a two-kill forecast to timing, frequency and actors.

Use four held first-kill timing bins and Jetty's smoothed directed edges,
paired with Larch's two-bin first-to-second transition. Move across from
the Keel first-kill law in stages. Preserve the full set of legal actors.
Permuting the conditional reply can change legality, so the wrong-player
control instead rotates first mass within the living roster of each team
and evaluates every subsequent legal response for the assigned actors.

The six casualty classes summarize at most the first two unique opposing
gun kills. A single kill against the first shooter's team after the first
cancels the count advantage. No ordering is inferred from tied ticks.
Project the predicted count law through Keel's separate held 15-second
transitions for ordinary clocks and review rounds, with a common reference.
Transfer only their differences in probability to the joint Larch forecast
by relative likelihood ratios, keeping all its structural zeros. Positive
multipliers on feasible classes preserve normalization. This is a
predictive sensitivity check on overlapping development panels.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from keelnet16 import SPLITS, I, J
from keelpay16 import path as prices
from keelpay16 import sample
from keelvalue16 import full, join, odds
from larchearly16 import LINK, WIN
from larchnet16 import path
from marshnet16 import priors
from marshscore16 import local
from order16 import weights
from scipy.special import expit
from tidetail16 import intervals


def norm(q, axes):
    return q / q.sum(axes, keepdims=True).clip(min=1.0e-30)


def counts(j):
    # Written in the Keel order for (T, CT) casualties.
    q = j.reshape(len(j), 2, 2, 7).sum(1)
    v = np.column_stack(
        [
            1 - q.sum((1, 2)),
            q[:, 1, :2].sum(1),
            q[:, 0, :2].sum(1),
            q[:, 1, 2:4].sum(1),
            q[:, :, 4:].sum((1, 2)),
            q[:, 0, 2:4].sum(1),
        ]
    )
    assert v.min() > -1.0e-6
    np.testing.assert_allclose(v.sum(1), 1.0)
    return v


def roll(gun, flow, price):
    mass = gun[:, :, None] * flow
    q = mass.sum(1)
    won = (mass * price).sum(1)
    law = np.c_[q[:, 0] - won[:, 0], won[:, 0], q[:, 1] - won[:, 1], won[:, 1], q[:, 2:]]
    np.testing.assert_allclose(law.sum(1), 1.0, atol=1.0e-6)
    assert law.min() > -1.0e-6
    return law.clip(min=0)


def mix(z, code, d, split, mark):
    with np.load(local(split)) as f:
        r = f["r"]
        old = f["raw_law_larch"]
        smooth = f["raw_law_qsmooth"]

    n = len(r)
    ix = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][ix], r)
    live = z["valid"][ix].reshape(n, 10, 5).any(2)
    peer = np.where(live, rotate(live), np.arange(10))
    np.testing.assert_array_equal(np.sort(peer, axis=1), np.broadcast_to(np.arange(10), peer.shape))
    order = peer[:, I] * 5 + peer[:, J] % 5

    with np.load(path(split, "linked")) as f:
        np.testing.assert_array_equal(r, f["r"])
        response = f["cond"].astype(float)
    with np.load(prices(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        payoff = f["full"]
    p = priors(split, r).astype(float).reshape(n, 5, 2, 2, 2, 25).sum(3)
    a, b = p[:, 0], p[:, 1]
    rate = a.sum((1, 2, 3), keepdims=True)
    chance = b.sum((1, 2, 3), keepdims=True)
    clock = b.sum((2, 3), keepdims=True)
    side = b.sum(3, keepdims=True)
    wrong = np.take_along_axis(b.reshape(n, 2, 50), order[:, None], 2).reshape(b.shape)
    assigned = norm(a, 3) * side
    time = norm(a, (2, 3)) * clock
    untimed = norm(b.sum(1, keepdims=True), (2, 3)) * clock
    joint = {}

    def link(key, mass):
        assert not (mass.reshape(n, 2, 50) * ~z["valid"][ix, None]).any()
        joint[key] = join(response * mass.reshape(n, 2, 50, 1))

    link("larch", a)
    np.testing.assert_allclose(joint["larch"], old, atol=1.0e-6)
    link("incidence", a * chance / rate)
    link("timing", time)
    link("side", assigned)
    link("roles", b)
    link("rotate", wrong)
    link("pool", untimed)
    link("trigger", p[:, 4])
    link("both", p[:, 2])
    link("same_rate", p[:, 3])
    link("blend", 0.5 * (a + b))
    with np.load(local(split)) as f:
        joint["continuous"] = smooth
        joint["hazard"] = f["raw_law_quad"]
    joint["average"] = 0.5 * (smooth + joint["roles"])
    actual = np.eye(29)[code[ix], 1:].reshape(n, 4, 7)
    seq = {k: full(j) for k, j in joint.items()}
    tally = {k: counts(j) for k, j in joint.items()}
    prices_by_name = {k: (v * payoff).sum(1) for k, v in seq.items()}
    frame = d.iloc[r]
    result = frame.win.to_numpy().astype(int)
    outcome = mark[ix] - (mark[ix] >= 2)
    label = np.eye(6)[np.where(outcome < 2, 2 * outcome + result, 2 + outcome)]
    np.testing.assert_array_equal(label @ WIN, result)
    rows = []

    def report(task, values, truth, tests, policy, w):
        losses = {k: ((v - truth) ** 2).reshape(n, -1).sum(1) for k, v in values.items()}
        delta = np.column_stack([losses[a] - losses[b] for a, b in tests])
        ci = intervals(frame, w, delta)
        for i, (a, b) in enumerate(tests):
            rows.append(
                dict(
                    split=split,
                    policy=policy,
                    task=task,
                    ref=a,
                    model=b,
                    n=n,
                    base=w @ losses[a],
                    score=w @ losses[b],
                    gain=w @ delta[:, i],
                    up=ci["series_up"][i],
                    low=ci["series_low"][i],
                    high=ci["series_high"][i],
                )
            )

    tests = [("larch", k) for k in seq if k != "larch"]
    tests += [
        ("incidence", "timing"),
        ("timing", "side"),
        ("side", "roles"),
        ("rotate", "roles"),
        ("pool", "roles"),
        ("continuous", "roles"),
        ("trigger", "roles"),
    ]
    with np.load(OUT / f"keelearly-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        flows = dict(f)
    with np.load(OUT / f"larchearly-{split}-pred-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        clocks = dict(f)
    for policy, version, w in [("review", "round", weights(frame)), ("clock", "natural", np.ones(n) / n)]:
        report("sequence", seq, full(actual), tests, policy, w)
        report("casualty", tally, counts(actual), tests, policy, w)
        report("price", prices_by_name, result, tests, policy, w)
        current = clocks["joint_" + policy]
        flow = flows[version + "_flow"]
        price = flows[version + "_price"]
        raw = {k: roll(m, flow, price) for k, m in tally.items()}
        output = {"base": current}
        for name in (
            "incidence",
            "timing",
            "side",
            "roles",
            "rotate",
            "continuous",
            "same_rate",
            "trigger",
            "both",
            "blend",
            "hazard",
        ):
            ratio = (raw[name] + 1.0e-6) / (raw["larch"] + 1.0e-6)
            output[name] = norm(current * ratio, 1)
        checks = [("base", k) for k in output if k != "base"] + [
            ("rotate", "roles"),
            ("side", "roles"),
            ("continuous", "roles"),
        ]
        report("resolution", {k: v @ LINK for k, v in output.items()}, label @ LINK, checks, policy, w)
        report("joint", output, label, checks, policy, w)
        win = {k: v @ WIN for k, v in output.items()}
        for k in ("roles", "continuous", "timing", "side"):
            win["shift" + k] = expit(odds(win["base"]) + odds(prices_by_name[k]) - odds(prices_by_name["larch"]))
            checks.append(("base", "shift" + k))
        report("win", win, result, checks, policy, w)
    return rows


if __name__ == "__main__":
    d = development()[0]
    z, code, _ = sample(d)
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        mark = f["y15"]
    df = pd.DataFrame([row for split in SPLITS for row in mix(z, code, d, split, mark)])
    df.to_csv(OUT / "marshmix.csv", index=False, float_format="%.10f")
    print(
        df.query("split=='strict' and policy=='review' and (task=='sequence' or model=='roles')").to_string(index=False)
    )
