"""Meranti. Seven-category forecast, timing, balance and T wins.

Use all held development pauses. Direction given a death is a
retrospective diagnostic, never a filter on live forecasts. Positive
gains reduce Brier, summed for multiclass forecasts and averaged
over living slots for player forecasts. Win uses one side. Report
calibration in fixed ten percent bins. Series bootstrap holds
predictions fixed. No confirmation or validation sample is used.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE
from merantinet16 import MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def expand(p, route, win, die, fire, onset):
    balance = np.c_[p[:, 0], p[:, 1:4] + p[:, 4:]]
    timing = np.c_[p[:, 0], p[:, 1:4].sum(1), p[:, 4:].sum(1)]
    late = np.c_[1 - p[:, 4:].sum(1), p[:, 4:]]
    q = route[:, 1:7] + route[:, 7:]
    return dict(
        path=p,
        route=route,
        win=win,
        slot_die=die,
        slot_fire=fire,
        onset=onset,
        balance=balance,
        timing=timing,
        late=late,
        death=1 - p[:, 0],
        tie=balance[:, 2],
        early=timing[:, 1],
        late_loss=timing[:, 2],
        trade=q[:, [1, 2, 4, 5]].sum(1),
        safe=q[:, 1] + q[:, 4],
        ct=balance[:, 1],
        t=balance[:, 3],
    )


def actual(t, g):
    return expand(
        np.eye(7)[g["path"]],
        np.eye(13)[g["route"]],
        t["won"],
        (g["lag"] < 999).astype(float),
        t["targets"][:, :, 0],
        np.eye(21)[t["start"]],
    )


def read(t, s, key):
    if key == "roster":
        with np.load(OUT / f"jarrahvalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(t["r"], f["r"])
            return dict(win=f["simple_direct"])
    with np.load(path(s, key)) as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        v = f["pred"].astype(float)
    p = expand(v[:, :7], v[:, 7:20], v[:, 20], v[:, 21:31], v[:, 31:41], v[:, 41:62])
    np.testing.assert_allclose(p["onset"][:, -1], p["route"][:, 0], atol=1.0e-6)
    if not key.endswith("parallel"):
        np.testing.assert_allclose(p["early"], p["onset"][:, :20:2].sum(1), atol=1.0e-6)
        assert (p["death"] + 1.0e-6 >= 1 - p["route"][:, 0]).all()
    return p


def score(d, t, g, y, s, rows):
    r = t["r"]
    x = np.arange(len(r))
    fired = (t["action"][..., [0, 4]].sum(2) * t["live"]).any(1)
    damage = t["action"][..., [2, 3, 6, 7]].any((1, 2))
    quiet = ~t["state"][..., 9].any((1, 2)) & ~fired & ~damage
    groups = dict(
        all=x,
        quiet=x[quiet],
        active=x[fired & ~damage],
        first=first(t["g"], t["clock"], -x),
        five=x[t["live"].all(1)],
        given=x[g["first"] < 999],
    )
    loss = {}
    for key in MAIN + ("roster",) + (TEST if s == "strict" else ()):
        p = read(t, s, key)
        if s == "strict" and key == "tree":
            np.savez(OUT / "merantiscore-local.npz", r=r, **p)
        cost = {}
        for goal, u in p.items():
            z = y[goal]
            err = (u - z) ** 2
            if goal.startswith("slot_"):
                err = (err * t["live"]).sum(1) / t["live"].sum(1)
            elif u.ndim == 2:
                np.testing.assert_allclose(u.sum(1), 1, atol=2e-6)
                err = err.sum(1)
            else:
                delta = np.bincount((u * 10).astype(int).clip(0, 9), u - z)
                rows.append(
                    dict(
                        split=s,
                        scope="cal",
                        model=key,
                        task=goal,
                        n=len(u),
                        score=u.mean(),
                        base=z.mean(),
                        ece=abs(delta).sum() / len(u),
                        nll=-np.log(np.where(z > 0, u, 1 - u).clip(1e-7, 1)).mean(),
                    )
                )
            cost[goal] = err
        if "balance" in p:
            sides = p["balance"][:, 1:]
            direction = sides / sides.sum(1, keepdims=True)
            cost["direction"] = ((direction - y["balance"][:, 1:]) ** 2).sum(1)
        loss[key] = cost
    if s == "strict":
        boot = bootstrap(d, r)
        for goal, a in loss["split_parallel"].items():
            if goal == "direction":
                continue
            b = loss["split_tree"][goal]
            rows.append(
                dict(
                    split=s,
                    scope="all",
                    task=goal,
                    model="split_tree",
                    ref="split_parallel",
                    n=len(a),
                    base=a.mean(),
                    score=b.mean(),
                    **boot(a - b),
                )
            )
    for name, idx in groups.items():
        boot = bootstrap(d, r[idx])
        for ref, cost in loss.items():
            if ref == "tree":
                continue
            for goal, err in cost.items():
                if (name == "given") != (goal == "direction"):
                    continue
                subset = ("balance", "path", "timing", "late", "win", "trade")
                if name not in ("all", "given") and (goal not in subset or (ref in TEST and ref != "winner")):
                    continue
                a = err[idx]
                b = loss["tree"][goal][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        model="tree",
                        ref=ref,
                        n=len(a),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(FILE) as f:
        g = dict(f)
    np.testing.assert_array_equal(t["r"], g["r"])
    y = actual(t, g)
    rows = []
    for s in SPLITS:
        score(d, t, g, y, s, rows)
    # Resolve the opening casualty from the victim side's perspective.
    for label, mask in dict(
        unanswered=np.isin(t["end"], [1, 4]), safe=np.isin(t["end"], [2, 5]), traded_dead=np.isin(t["end"], [3, 6])
    ).items():
        victim_t = t["end"][mask] < 4
        delta = g["diff"][mask] * np.where(victim_t, 1, -1)
        win = t["won"][mask] == victim_t
        rows.append(
            dict(
                scope="observed",
                task=label,
                n=len(win),
                behind=(delta < 0).sum(),
                level=(delta == 0).sum(),
                ahead=(delta > 0).sum(),
                wins=win.sum(),
                rate=win.mean(),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "merantiscore.csv", index=False, float_format="%.9f")
    print(table.query("scope=='all' and task=='path' and ref=='parallel'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
