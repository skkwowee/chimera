"""Evaluate five-second replacements, the fight and their joint value.

The initial CT can be outside the radius. 'Near' restricts to inside.
Score slot and replacement with explicit outside mass. The causal
ordering of fight and movement within the window is unknown. Pricing
with the older Birch law holds the network's continuation fixed.
Series intervals exclude adaptive development selection.
"""

import numpy as np
import pandas as pd
from cedargrid16 import FILE
from cedarnet16 import MAIN, SPLITS, TEST, path
from history16 import OUT, development
from larchearly16 import LINK, WIN
from oaknet16 import read
from pinescore16 import loss
from shoalscore16 import checks
from tarnscore16 import score29
from yarncheck16 import metrics


def site(p, y, slot):
    err = p["state"] - np.eye(8)[y]

    def sq(x):
        return (x * x).sum(1)

    def err_slot(v, t):
        a = v - t
        return sq(a) + a.sum(1) ** 2

    spot = np.eye(6)[slot, :5]
    replace = spot * np.isin(y, [1, 3])[:, None]
    return dict(
        state=sq(err),
        cover=err[:, [0, 1, 3]].sum(1) ** 2,
        vacant=err[:, [2, 4]].sum(1) ** 2,
        replaced=err[:, [1, 3]].sum(1) ** 2,
        dead=err[:, [3, 4]].sum(1) ** 2,
        dead_replaced=err[:, 3] ** 2,
        held=err[:, 0] ** 2,
        plant=err[:, 5] ** 2,
        slot=err_slot(p["spots"], spot),
        replacement=err_slot(p["who"].sum(1), replace),
    )


def run(rows, s, d, z, c):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    frame = d.iloc[r].reset_index(drop=True)
    np.testing.assert_array_equal(r, c["r"][ix])
    mask = z["known"][ix]
    y = c["state"][ix]
    slot = c["slot"][ix]
    near = c["near"][ix]
    full = r >= 0
    truth = np.eye(6)[z["target"][ix]]
    seq = np.eye(29)[z["code"][ix]]
    with np.load(OUT / f"birchscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        best = f["half"]
    keys = MAIN + (TEST if s == "strict" else ())
    prob = {}
    result = {}
    fight = {"birch": score29(best, seq)}
    delta = {}
    for key in keys:
        with np.load(path(s, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            p = {k: f[k].astype(float) for k in f.files if k not in ("r", "actor")}
        result[key] = loss(p["direct"], truth)
        if key == "pure":
            continue
        np.testing.assert_allclose(p["state"].sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(p["spots"].sum(1), p["state"][:, [0, 1, 3]].sum(1), atol=1e-6)
        prob[key] = {k: p[k] for k in ("state", "spots", "who")}
        if key in ("link", "joint"):
            fight[key] = score29(p["fight"], seq)
            priced = (best[:, :, None] * p["byfight"]).sum(1)
            result[key + "_chain"] = loss(p["chain"], truth)
            result[key + "_priced"] = loss(priced, truth)
            delta[key] = (priced - p["chain"]) @ WIN
    prob["mix"] = {k: np.mean([prob[a][k] for a in MAIN], axis=0) for k in prob["joint"]}
    bank = {k: site(p, y, slot) for k, p in prob.items()}
    core = [("joint", "link"), ("direct", "joint"), ("direct", "link"), ("link", "mix")]
    checks(
        rows, s, frame, "site", bank, core + [(k, "joint") for k in keys if k not in MAIN + ("pure",)], mask, "clock"
    )
    checks(rows, s, frame, "near", bank, core, mask & near, "clock")
    checks(rows, s, frame, "fight", fight, [("joint", "link"), ("birch", "joint"), ("birch", "link")], full, "clock")
    pairs = [("direct", "joint"), ("joint", "link")]
    if "pure" in keys:
        pairs.extend([("pure", k) for k in MAIN])
    for k in ("joint", "link"):
        pairs.extend([(k, k + "_chain"), (k, k + "_priced"), (k + "_chain", k + "_priced")])
    for policy in ("clock", "review"):
        checks(rows, s, frame, "value", result, pairs, full, policy)
        with np.load(OUT / f"birchblend-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            base = f["both"]
        with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            flow = f["relay_none"] @ LINK
        w = frame.win.to_numpy()
        b = dict(base=metrics(w, base))
        for k, v in delta.items():
            b[k] = metrics(w, np.clip(base + 0.25 * v, flow[:, 3], 1 - flow[:, 2]))
        checks(rows, s, frame, "shift", b, [("base", k) for k in delta], full, policy)


if __name__ == "__main__":
    d = development()[0]
    z = read()
    rows = []
    with np.load(FILE) as f:
        c = {k: f[k] for k in ("state", "slot", "near", "r")}
    for s in SPLITS:
        run(rows, s, d, z, c)
    pd.DataFrame(rows).to_csv(OUT / "cedarscore.csv", index=False, float_format="%.10f")
