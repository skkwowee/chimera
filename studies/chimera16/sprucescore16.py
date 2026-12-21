"""Two different firearm damage links, trades and survival, development only.

Test the second link without access to the first one. Compare the
marginalized chain to a simultaneous direct second prediction and to
their average. Evaluate personal, engagement, site and resolution
forecasts, including a swap of the predicted 29-state engagement law
for Birch's held distribution. Use equal clocks for tactical tasks and
both equal clocks and review weighting for winner. Series intervals
are pointwise at frozen forecasts. No adjustment for search.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from leanwarn16 import bounds
from maplelinks16 import metrics
from maplenet16 import path as maple
from pinescore16 import loss
from reednet16 import inputs
from shoalscore16 import checks, event
from sprucegrid16 import GRID
from sprucenet16 import MAIN, SPLITS, TEST, path
from tarnscore16 import pair, score29


def alerts(rows, s, f, p, obs, delay, k):
    group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()

    def add(task, x, hit, cut):
        a = np.flatnonzero(x >= cut)
        if not len(a):
            return
        a = a[np.lexsort((f.seconds.to_numpy()[a], group[a]))]
        idx = a[np.unique(group[a], return_index=True)[1]]
        m = hit[idx]
        lo, hi = bounds(m, f.series.to_numpy()[idx])
        lag = delay[idx[m]]
        rows.append(
            dict(
                split=s,
                policy="clock",
                scope="alert",
                task=task,
                model=k,
                n=len(idx),
                cut=cut,
                rate=m.mean(),
                hits=m.sum(),
                expected=x[idx].mean(),
                lo=lo,
                hi=hi,
                median=np.median(lag) / 64 if len(lag) else np.nan,
                late=(lag > 64).sum(),
            )
        )

    for cut in (0.1, 0.2, 0.3):
        add("named", p.max(1), p.argmax(1) == obs, cut)
        add("any", p.sum(1), obs < 50, cut + 0.1)


def report(rows, z, a, g, d, s):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    f = d.iloc[r].reset_index(drop=True)
    live = z["live"][ix]
    known = z["known"][ix]
    all_ = r >= 0
    goal = np.eye(6)[z["target"][ix]]
    code = np.eye(29)[z["code"][ix]]
    site = np.eye(7)[z["site"][ix]]
    actor = a["aux"][ix]
    personal = g["label"][ix]
    first = np.eye(101)[g["first"][ix], :100].reshape(len(r), 2, 50)
    obs = g["second"][ix]
    second = np.eye(51)[obs, :50]
    rel = np.eye(8)[g["rel"][ix], :7]
    delay = g["delay"][ix]

    def read(file, fields=None):
        with np.load(file) as h:
            np.testing.assert_array_equal(r, h["r"])
            return {j: h[j].astype(float) for j in (fields or h.files) if j != "r"}

    best = read(OUT / f"birchscore-{s}-local.npz", ["half"])["half"]
    prior = read(OUT / f"maplelinks-{s}-local.npz", ["before", "pool"])
    value = {}
    fight = {"birch": score29(best, code)}
    people = {}
    damage = {"birch": event(prior["before"], first)}
    after = {}
    types = {}
    sub = {}
    models = list(MAIN) + (list(TEST) if s == "strict" else [])

    def actor_loss(p):
        return {
            tag + "_" + key: val
            for j, tag in enumerate(("target", "source"))
            for key, val in metrics(p[:, :, j], personal[:, :, j], live).items()
        }

    sub["maple_pool"] = actor_loss(prior["pool"])
    for k in ["maple"] + models:
        p = read(maple(s, "links") if k == "maple" else path(s, k))
        value[k] = loss(p["direct"], goal)
        fight[k] = score29(p["fight"], code)
        value[k + "_chain"] = loss(p["chain"].sum(1), goal)
        value[k + "_priced"] = loss((best[:, :, None] * p["byfight"]).sum(1), goal)
        costs = ((p["actor"] - actor) ** 2).sum(1) / live.sum(1)[:, None]
        people[k] = dict(
            zip(["near", "death", "sustained", "gap", "dealt", "taken", "opener", "traded"], costs.T, strict=True)
        )
        people[k]["site"] = ((site - p["site"]) ** 2).sum(1)
        sub[k] = actor_loss(p["edges"])
        if k in ("maple", "solo"):
            continue
        damage[k] = event(p["first"][:, :100].reshape(first.shape), first)
        chain, direct = p["next_pair"], p["next_direct"][:, :50]
        for suffix, law in [("", chain), ("_direct", direct), ("_mix", (chain + direct) / 2)]:
            after[k + suffix] = pair(law, second)
            if k == "reply":
                alerts(rows, s, f, law, obs, delay, k + suffix)
        err = p["types"] - rel
        types[k] = dict(
            multi=(err**2).sum(1) + err.sum(1) ** 2,
            reverse=err[:, 0] ** 2,
            focus=err[:, 1] ** 2,
            switch=err[:, 2] ** 2,
            cover=err[:, 3] ** 2,
            divert=err[:, 4] ** 2,
            related=err[:, :5].sum(1) ** 2,
        )
    if s == "strict":
        value["pure"] = loss(read(maple(s, "pure"), ["direct"])["direct"], goal)
    full = [(k, "reply") for k in models if k != "reply"]
    core = [p for p in full if p[0] != "solo"]
    tests = [("maple", "reply")] + full
    checks(rows, s, f, "first", damage, [("birch", "reply")] + core, all_, "clock")
    checks(
        rows,
        s,
        f,
        "second",
        after,
        core
        + [
            ("reply_direct", "reply"),
            ("reply", "reply_mix"),
            ("reply_direct", "reply_mix"),
            ("flat_direct", "reply_direct"),
            ("pose_direct", "reply_direct"),
            ("flat_mix", "reply_mix"),
        ],
        all_,
        "clock",
    )
    checks(rows, s, f, "relation", types, core, all_, "clock")
    checks(rows, s, f, "fight", fight, tests + [("birch", "reply")], all_, "clock")
    checks(rows, s, f, "actors", people, tests, known, "clock")
    checks(rows, s, f, "personal", sub, tests + [("maple_pool", "reply")], all_, "clock")
    branch = [
        ("reply", "reply_chain"),
        ("reply", "reply_priced"),
        ("maple_chain", "reply_chain"),
        ("pose_chain", "reply_chain"),
    ]
    if s == "strict":
        branch.extend([("pure", "reply"), ("pure", "reply_chain"), ("solo_chain", "reply_chain")])
    for policy in ("clock", "review"):
        checks(rows, s, f, "value", value, tests + branch, all_, policy)
    print(s, flush=True)


if __name__ == "__main__":
    z, a = inputs()
    d = development()[0]
    with np.load(GRID) as h:
        np.testing.assert_array_equal(z["r"], h["r"])
        g = {k: h[k] for k in ("first", "second", "delay", "rel", "label")}
    rows = []
    for s in SPLITS:
        report(rows, z, a, g, d, s)
    pd.DataFrame(rows).to_csv(OUT / "sprucescore.csv", index=False, float_format="%.10f")
