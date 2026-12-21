"""First pickup, contested possession, support, price and controls.

Compare first collector and five-second possession separately. A
positive gain favors the second forecast. First pickup is only scored
on clocks where no T currently holds C4. Named scores include a
no-player outcome. The pair score distinguishes carrier and closest
other T inside the radius at five seconds, including an outside state.
Only the explicitly conditional rank test uses actual support cases.
Uniform clock weights for spatial outcomes. Both policies for winner.
Bootstrap whole series at fixed forecasts on overlapping development
panels. Selection and training uncertainty are excluded.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from oaknet16 import read
from pinescore16 import loss
from rowangrid16 import FILE
from rowannet16 import MAIN, SPLITS, TEST, path
from shoalscore16 import checks
from tarnscore16 import score29


def event(p, t):
    x = p - t
    return (x.reshape(len(x), -1) ** 2).sum(1) + x.reshape(len(x), -1).sum(1) ** 2


def player(p, y):
    t = np.eye(6)[y]
    return dict(named=((p - t) ** 2).sum(1), any=(p[:, 5] - t[:, 5]) ** 2, miss=(p.argmax(1) != y).astype(float))


def report(rows, d, z, g, s):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    f = d.iloc[r].reset_index(drop=True)
    loose = g["loose"][ix]
    mask = z["known"][ix]
    active = mask & loose
    y = g["state"][ix]
    own = g["holder"][ix]
    help_ = g["partner"][ix]
    first = g["first"][ix]
    goal = np.eye(6)[z["target"][ix]]
    code = np.eye(29)[z["code"][ix]]
    target = np.eye(7)[y]
    picked = np.eye(6)[own, :5]
    pair = picked[:, :, None] * np.eye(6)[help_, None, :5]
    live = z["live"][ix]
    all_ = r >= 0
    with np.load(OUT / f"birchscore-{s}-local.npz") as b:
        np.testing.assert_array_equal(b["r"], r)
        best = b["half"]
    bank = {}
    value = {}
    fight = {"birch": score29(best, code)}
    for k in MAIN + (TEST if s == "strict" else ()):
        with np.load(path(s, k)) as h:
            np.testing.assert_array_equal(h["r"], r)
            p = {j: h[j].astype(float) for j in h.files if j != "r"}
        bank[k] = p
        value[k] = loss(p["direct"], goal)
        if k in ("plain", "joint"):
            fight[k] = score29(p["fight"], code)
            value[k + "_chain"] = loss(p["chain"], goal)
            value[k + "_priced"] = loss((best[:, :, None] * p["byfight"]).sum(1), goal)
    bank["mix"] = {k: 0.5 * (bank["joint"][k] + a) for k, a in bank["direct"].items()}
    core = [("plain", "joint"), ("direct", "joint"), ("plain", "mix"), ("direct", "mix")]
    control = [(k, "joint") for k in TEST] if s == "strict" else []

    def status(p):
        e = p["state"] - target
        who = p["who"].sum(1)
        supplied = p["pair"]
        a = picked * ((y == 2) | (y == 3))[:, None]
        return dict(
            state=(e**2).sum(1),
            possession=e[:, 1:4].sum(1) ** 2,
            loose=e[:, 0] ** 2,
            at=e[:, 2:4].sum(1) ** 2,
            supported=e[:, 3] ** 2,
            plant=e[:, 4] ** 2,
            holder=event(who, picked),
            arriver=event(p["who"][:, 1:].sum(1), a),
            pair=event(supplied, pair),
            escort=event(supplied.sum(1), pair.sum(1)),
        )

    scores = {k: status(p) for k, p in bank.items()}
    checks(rows, s, f, "all", scores, core + control, mask, "clock")
    checks(rows, s, f, "loose", scores, core + control, active, "clock")
    checks(rows, s, f, "held", scores, core, mask & ~loose, "clock")

    def rank(p):
        q = p["pair"].sum(1)
        q = q / q.sum(1, keepdims=True).clip(min=1e-12)
        return dict(escort=((q - pair.sum(1)) ** 2).sum(1), miss=(q.argmax(1) != help_).astype(float))

    checks(rows, s, f, "given_support", {k: rank(v) for k, v in bank.items()}, core, mask & (y == 3), "clock")
    with np.load(OUT / f"wakesite-{s}-readout-local.npz") as h:
        np.testing.assert_array_equal(h["r"], r)
        wake = h["site"][:, 2:4].sum(1)
        older = h["fate"][:, :, 3]
    cost = {k: dict(at=v["at"]) for k, v in scores.items()}
    cost["wake"] = dict(at=(wake - np.isin(y, [2, 3])) ** 2)
    cost["blend"] = dict(at=(0.5 * (wake + bank["mix"]["state"][:, 2:4].sum(1)) - np.isin(y, [2, 3])) ** 2)
    for name, use in [("total", mask), ("unheld", active), ("carried", mask & ~loose)]:
        checks(rows, s, f, name, cost, [("wake", "mix"), ("wake", "blend"), ("wake", "direct")], use, "clock")
    old = z["aux"][ix, :, 0]
    present = {"wake": older}
    for k in ("joint", "direct", "mix", "plain"):
        p = bank[k]
        present[k] = p["band"][:, :, :4].sum(2) * p["state"][:, :4].sum(1, keepdims=True) * live
    present["half"] = 0.5 * (present["mix"] + older)

    def closeness(p):
        sq = (p - old) ** 2
        return dict(
            t=sq[:, :5].sum(1) / live[:, :5].sum(1),
            ct=sq[:, 5:].sum(1) / live[:, 5:].sum(1),
            all=sq.sum(1) / live.sum(1),
        )

    checks(
        rows,
        s,
        f,
        "presence",
        {k: closeness(v) for k, v in present.items()},
        core + [("wake", "mix"), ("wake", "half")],
        mask,
        "clock",
    )
    with np.load(OUT / f"rowanrace-{s}-local.npz") as a:
        np.testing.assert_array_equal(a["r"], r[loose])
        pick = {k: v["pickup"][loose] for k, v in bank.items()}
        final = {k: np.c_[v["who"].sum(1), 1 - v["who"].sum((1, 2))][loose] for k, v in bank.items()}
        for k in a.files:
            if k.startswith("first_"):
                pick["log_" + k[6:]] = a[k]
            elif k.startswith("holder_"):
                final["log_" + k[7:]] = a[k]
    for task, truth, group, ok in [("first", first, pick, all_), ("final", own, final, mask)]:
        group["pool"] = 0.5 * (group["mix"] + group["log_full"])
        pairs = (
            core + control + [("log_static", "log_full"), ("log_full", "mix"), ("mix", "pool"), ("log_full", "pool")]
        )
        if task == "first":
            pairs += [("log_motion", "log_full"), ("log_stale", "log_full"), ("log_wrong", "log_full")]
        checks(
            rows,
            s,
            f[loose].reset_index(drop=True),
            task,
            {k: player(v, truth[loose]) for k, v in group.items()},
            pairs,
            ok[loose],
            "clock",
        )
        pred = group["pool"][:, :5]
        slot = pred.argmax(1)
        p = pred.max(1)
        for cut in (0.35, 0.5, 0.7, 0.85):
            use = ok[loose] & (p >= cut)
            if not use.any():
                continue
            hit = slot[use] == truth[loose][use]
            rows.append(
                dict(
                    split=s,
                    scope="alerts",
                    policy="clock",
                    task=task,
                    model="pool",
                    n=use.sum(),
                    forecast=p[use].mean(),
                    observed=hit.mean(),
                    hits=hit.sum(),
                    cut=cut,
                )
            )
    checks(rows, s, f, "fight", fight, [("birch", "joint"), ("plain", "joint")], all_, "clock")
    tests = [
        ("direct", "joint"),
        ("direct", "joint_chain"),
        ("direct", "joint_priced"),
        ("joint", "joint_chain"),
        ("joint", "joint_priced"),
        ("plain", "joint"),
    ]
    for policy in ("clock", "review"):
        checks(rows, s, f, "value", value, tests, all_, policy)
    np.savez(
        OUT / f"rowanscore-{s}-local.npz",
        r=r,
        loose=loose,
        wake=wake,
        presence=present["mix"],
        pick=pick["pool"],
        final=final["pool"],
        **{k: bank["mix"][k] for k in ("state", "who", "pair")},
    )
    print(s, flush=True)


if __name__ == "__main__":
    z = read()
    d = development()[0]
    with np.load(FILE) as h:
        g = {k: h[k] for k in ("r", "loose", "state", "holder", "partner", "first")}
    np.testing.assert_array_equal(z["r"], g["r"])
    rows = []
    for s in SPLITS:
        report(rows, d, z, g, s)
    pd.DataFrame(rows).to_csv(OUT / "rowanscore.csv", index=False, float_format="%.10f")
