"""Does adaptation to completed rounds add to current roster strength?

Two spectator baselines are Aspen Travel and Rowanflow Credit_context.
Online adds the signed low-equipment survival residual from Rowanstart
to Credit_context. Score each clock against the applicable current
forecast. Compare team-level masks, skipping the previous round and
reducing the shift near zero and one. Also price the change in expected
five-second C4 approach and retention. No current outcome updates the
forecast. Out-of-fold development predictions only. Bootstrap intervals
are conditional on the forecasts and omit substantial selection effects.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK
from oaknet16 import SPLITS
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(rows, d, s, policy):
    with np.load(OUT / f"rowanflow-{s}-{policy}-local.npz") as f:
        r = f["r"]
        travel = f["travel"]
        credit = f["credit_context"]
        guard = f["guard"]
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    with np.load(OUT / f"rowanstart-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(travel, f["travel"])
        delta = f["offset"]
        team = f["offset_team"]
        delayed = f["offset_skip"]
        weak = f["map_weak"]
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        flow = f["relay_none"] @ LINK

    def clip(a):
        return np.clip(a, flow[:, 3], 1 - flow[:, 2])

    np.testing.assert_allclose(clip(travel + delta), weak, atol=1.0e-7)
    rd = frame["round"].to_numpy()
    assert np.all(delta[rd == 1] == 0)
    groups = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    _, idx, inv = np.unique(groups, return_index=True, return_inverse=True)
    np.testing.assert_allclose(delta[idx][inv], delta)
    with np.load(OUT / f"rowanscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        loose = f["loose"]
        state = f["state"]
        possession = state[:, 2:4].sum(1) - f["wake"]
        extra = np.zeros(len(r))
        extra[loose] = f["final"][:, :5].sum(1) - state[loose, 1:4].sum(1)
    online = clip(credit + delta)
    bank = dict(
        travel=travel,
        credit=credit,
        weak=weak,
        online=online,
        team=clip(credit + team),
        skip=clip(credit + delayed),
        guard=clip(guard + delta),
        half=clip(credit + 0.5 * delta),
        smooth=clip(credit + delta * (4 * credit * (1 - credit))),
        larger=clip(credit + 1.5 * delta),
        approach=clip(online + 0.10 * possession),
        retained=clip(online + 0.10 * extra),
    )
    book = {k: metrics(y, v) for k, v in bank.items()}
    core = [("travel", "online"), ("credit", "online"), ("weak", "online"), ("travel", "smooth")]
    samples = dict(
        all=r >= 0,
        opening=frame.seconds.to_numpy() == 10,
        early=rd <= 6,
        late=rd >= 13,
        close=abs(travel - 0.5) < 0.1,
        other_maps=~frame["map"].isin(["mirage", "ancient"]).to_numpy(),
        loose=loose,
        held=~loose,
    )
    for name, use in samples.items():
        tests = core
        if name == "all":
            tests = core + [("online", k) for k in bank if k not in ("travel", "credit", "weak", "online")]
        if name == "loose":
            tests = tests + [("online", "retained"), ("online", "approach")]
        checks(rows, s, frame, name, book, tests, use, policy)
    if s == "strict":
        for name in frame["map"].unique():
            mask = frame["map"].to_numpy() == name
            checks(rows, s, frame, name, book, [("travel", "online")], mask, policy)
            checks(rows, s, frame, "omit_" + name, book, [("travel", "online")], ~mask, policy)
    w = weights(frame) if policy == "review" else np.ones(len(r)) / len(r)
    for k, p in bank.items():
        changed = (p >= 0.5) != (travel >= 0.5)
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
    np.savez(OUT / f"rowanblend-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "rowanblend.csv", index=False, float_format="%.10f")
