"""Nyssa. Held forecasts before an opponent, victim or exchange is known.

Positive gains reduce error. Brier summed over categories, averaged
over live slots per pause for death and fire. Bin calibration at 10%
increments. The two-victim score includes all rows. A first death
after three seconds never qualifies for a second, even if another
player dies by five seconds. Normalize conditional sequence forecasts
before taking ranked nominees. Keep ties in the main metric.
Intervals resample series holding the forecasts fixed.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from merantibank16 import FILE
from merantinet16 import path as parent
from merantiscore16 import actual, expand
from nyssabank16 import FILE as EXTRA
from nyssanet16 import MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def read(t, s, key):
    legacy = key == "meranti"
    src = parent(s, "split_tree" if s == "strict" else "tree") if legacy else path(s, key)
    with np.load(src) as f:
        np.testing.assert_array_equal(t["r"], f["r"])
        v = f["pred"].astype(float)
    die = v[:, 21:31] if legacy else v[:, 77:87]
    p = expand(v[:, :7], v[:, 7:20], v[:, 20], die, v[:, 31:41], v[:, 41:62])
    if not legacy:
        p["second"] = v[:, 66:77]
        p["double"] = 1 - v[:, 76]
    if key == "full":
        p["joint"] = v[:, 98:].reshape(-1, 10, 11)
    return p


def rank(p, y, t, g, h, rows):
    for goal in ("slot_die", "second"):
        score = p[goal][:, :10]
        j = score.argmax(1)
        b = np.arange(len(j))
        hit = y[goal][b, j] > 0
        lag = g["lag"][b, j] if goal == "slot_die" else h["delay"]
        rows.append(
            dict(
                split="strict",
                scope="pick",
                model="full",
                task=goal,
                n=len(j),
                hits=hit.sum(),
                forecast=score.max(1).mean(),
                rate=hit.mean(),
                median=np.median(lag[hit]) / 64,
                one=(hit & (lag >= 64)).sum(),
            )
        )
    # Retrospective contrasts from the first casualty's side.
    one = t["start"] // 2
    second = h["second"]
    active = one < 10
    same = (one // 5 == second // 5) & active
    known = (t["author"] >= 0) & active
    attacker = (1 - one // 5) * 5 + t["author"]
    back = (second < 10) & known & (second == attacker)
    for name, use in dict(
        first_only=active & (second == 10), same=same, attacker=back, other=active & (second < 10) & ~same & ~back
    ).items():
        won = t["won"][use] == (one[use] < 5)
        diff = g["diff"][use] * np.where(one[use] < 5, 1, -1)
        rows.append(
            dict(
                scope="observed",
                task=name,
                n=use.sum(),
                wins=won.sum(),
                rate=won.mean(),
                level=(diff == 0).sum(),
                ahead=(diff > 0).sum(),
                behind=(diff < 0).sum(),
                tied=h["tied"][use].sum(),
            )
        )


def score(d, t, g, h, y, s, rows):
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
        no_tie=x[~h["tied"]],
        multi=x[h["danger"].any(1)],
    )
    loss = {}
    for key in MAIN + ("meranti",) + (TEST if s == "strict" else ()):
        p = read(t, s, key)
        if key == "full":
            if s == "strict":
                rank(p, y, t, g, h, rows)
                np.savez(OUT / "nyssascore-local.npz", r=r, **p)
            p.pop("joint")
        cost = {}
        for goal, u in p.items():
            z = y[goal]
            err = (u - z) ** 2
            if goal.startswith("slot_"):
                err = (err * t["live"]).sum(1) / t["live"].sum(1)
                if goal == "slot_die":
                    j = h["danger"]
                    if s == "strict":
                        vals = (u - z) ** 2
                        rows.append(
                            dict(
                                split=s,
                                scope="exposed",
                                model=key,
                                task=goal,
                                n=j.sum(),
                                score=vals[j].mean(),
                                rate=z[j].mean(),
                                forecast=u[j].mean(),
                            )
                        )
            elif u.ndim == 2:
                np.testing.assert_allclose(u.sum(1), 1, atol=2.0e-6)
                err = err.sum(1)
            if goal in ("slot_die", "double", "win", "trade", "death"):
                if u.ndim == 1:
                    a, b = u, z
                else:
                    a, b = u[t["live"]], z[t["live"]]
                delta = np.bincount((a * 10).astype(int).clip(0, 9), a - b)
                rows.append(
                    dict(
                        split=s,
                        scope="cal",
                        model=key,
                        task=goal,
                        n=len(a),
                        forecast=a.mean(),
                        rate=b.mean(),
                        ece=abs(delta).sum() / len(a),
                        nll=-np.log(np.where(b > 0, a, 1 - a).clip(1.0e-7, 1)).mean(),
                    )
                )
            cost[goal] = err
        loss[key] = cost
    for name, idx in groups.items():
        boot = bootstrap(d, r[idx])
        for ref, cost in loss.items():
            if ref == "full":
                continue
            for goal, err in cost.items():
                if name != "all" and (ref in TEST or goal not in ("slot_die", "second", "path", "win")):
                    continue
                a, b = err[idx], loss["full"][goal][idx]
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=goal,
                        model="full",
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
    with np.load(EXTRA) as f:
        h = dict(f)
    for a in (g, h):
        np.testing.assert_array_equal(t["r"], a["r"])
    y = actual(t, g)
    y.update(second=np.eye(11)[h["second"]], double=(h["second"] < 10).astype(float))
    rows = []
    for s in SPLITS:
        score(d, t, g, h, y, s, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "nyssascore.csv", index=False, float_format="%.9f")
    print(table.query("scope=='all' and task=='slot_die' and ref=='top'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
