"""Schefferite. Are the competing clocks distinct from side strength?

Reuse Johannsenite's development helper opportunities, reciprocal sight
and conditional role forecasts. Stock appends the living count with
current equipment value strictly above 2898 and the sum of armor/100,
both victim team minus other team. Compact already includes both sides'
live counts, total health and equipment, participant health, side and time.
The cut was picked on development labels. Thresholds, armor coverage,
relative strength in the duel or the rest of the team, and historical
team performance are exploratory controls. Role means just the victim and
attacker. Reserve excludes both. Wrong_role rotates them to teammates.

Team uses only completed earlier rounds of this demo. Track side flips
with anonymous roster order. Measure win differential, gun kill advantage
and advantage in getting the opening gun kill, divided by the square root
of completed rounds plus 8. This controls some differences in form, not
pre-match ability. Skip ignores the immediately preceding round.

Clock uses the original forecasts with the new round price. Both adds
Stock to clock inputs too. History adds Stock and Team to clock inputs and the price. Suffix
reverse flips predicted shot timing, class uses the direct Own forecast.
Duel, Ready, Wrong and Reverse follow Johannsenite. Pair and Balance
mean the original two players' joint death outcome and the sign of ten
players' net deaths respectively after 64 ticks. Clock integrates victim
winning before the helper shoots, helper gun damage and remaining cases
over those outcomes. The hypothetical prices are fit inside each training
fold, with only predicted events used on held readings.

First is one reading per round. Fixed-score series intervals omit refit
and selection variability. The observations can overlap. Spectator
estimates do not establish perception or causality. Two independent
feature builds and fits share one in-memory opportunity and weapon scan.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import jadeitevalue16 as j
import johannsenitevalue16 as jo
import numpy as np
import pandas as pd
import petedunnitevalue16 as p
from reefgrid16 import read as roster

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-schefferitevalue.csv"
REPORT = c.OUT / "schefferitevalue.csv"


def team_form(world, z):
    d = world.reset_index(drop=True)
    team = roster()[:, 0] // 5
    assert len(team) == len(d)
    a = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    _, first, index = np.unique(a, return_index=True, return_inverse=True)
    rows = d.iloc[first]
    side = np.where(team[first] == 0, 1, -1)
    assert (side[index] == np.where(team == 0, 1, -1)).all()
    with np.load(c.OUT / "popfire-local.npz") as f:
        data = f["events"]
    r, t, src, dest, g, kind, _ = data.T
    ok = (src >= 0) & (dest >= 0) & (src // 5 != dest // 5) & (g == 1) & (kind == 1)
    slots = index[r[ok]]
    sign = np.where(src[ok] < 5, 1, -1) * side[slots]
    kills = np.bincount(slots, weights=sign, minlength=len(first))
    earliest = np.full(len(first), 10**9)
    np.minimum.at(earliest, slots, t[ok])
    opening = np.bincount(slots, weights=sign * (t[ok] == earliest[slots]), minlength=len(first)).clip(-1, 1)
    history = np.column_stack([(2 * rows.win.to_numpy(float) - 1) * side, kills, opening])
    result = np.zeros((len(rows), 3))
    skip = np.zeros_like(result)
    for ix in rows.groupby(["series", "demo"]).indices.values():
        order = ix[np.argsort(rows.iloc[ix]["round"].to_numpy())]
        np.testing.assert_array_equal(rows.iloc[order]["round"], np.arange(1, len(ix) + 1))
        cumulative = np.vstack([np.zeros((1, 3)), np.cumsum(history[order], 0)])
        count = np.arange(len(order))
        result[order] = cumulative[count] / np.sqrt(count[:, None] + 8)
        count = (count - 1).clip(0)
        skip[order] = cumulative[count] / np.sqrt(count[:, None] + 8)
    pos = index[z["r"]]
    victim = side[pos] * np.where(z["v"] < 5, 1, -1)
    return result[pos] * victim[:, None], skip[pos] * victim[:, None]


def strength(world, z, base):
    order = z["pos"]
    alive = order[:, :, 5] > 0
    friends = (np.arange(10) // 5) == (z["v"][:, None] // 5)
    sign = alive * np.where(friends, 1.0, -1.0)
    armor = (order[:, :, 6] / 100).clip(0, 1)
    money = order[:, :, 7]
    threshold = money > 2898

    def total(mask):
        return np.column_stack([(sign * mask * threshold).sum(1), (sign * mask * armor).sum(1)])

    def slots(v, j):
        return (np.arange(10) == v[:, None]) | (np.arange(10) == j[:, None])

    direct = slots(z["v"], z["j"])
    peer = c.rotate(alive)
    r = np.arange(len(base))
    alternate = slots(peer[r, z["v"]], peer[r, z["j"]])
    stock = total(alive)
    kit = jo.power(z, base)
    np.testing.assert_allclose(stock, kit[:, -2:])
    team, skip = team_form(world, z)
    a, b = stock.T
    covered = (sign * (armor > 0)).sum(1)
    full = (sign * (armor >= 0.99)).sum(1)
    core = np.c_[base, stock]
    tables = dict(
        compact=base,
        kit=kit,
        armor=np.c_[base, b],
        count=np.c_[base, a],
        stock=core,
        covered=np.c_[base, a, covered],
        full=np.c_[base, a, full],
        role=np.c_[base, total(direct)],
        reserve=np.c_[base, total(~direct)],
        role_split=np.c_[core, total(direct)],
        wrong_role=np.c_[core, total(alternate)],
        team=np.c_[base, team],
        form=np.c_[core, team],
        score=np.c_[core, team[:, 0]],
        skip=np.c_[core, skip],
        health=np.c_[base, a, (armor * sign * order[:, :, 5] / 100).sum(1)],
    )
    for cut in (1800, 2300, 2600, 2800, 3000, 3200, 3500, 4000):
        tables["cut" + str(cut)] = np.c_[base, (sign * (money > cut)).sum(1), b]
    flags = dict(
        equal=base[:, 0] == base[:, 1],
        level=a == 0,
        armored=np.abs(b) < 0.5,
        imbalance=np.abs(b) >= 1,
        under=b <= -1,
        over=b >= 1,
        pistols=np.max(alive * money, axis=1) < 2400,
        even=(a == 0) & (base[:, 0] == base[:, 1]),
        richer=a >= 1,
        poor=a <= -1,
        prior=np.abs(team[:, 0]) >= 0.75,
    )
    return tables, flags


def controls(estimate, branches, gates):
    # Copy branch predictions and conditional P(Help|not Own) exactly,
    # changing only the forecast for who can act first.
    for source, prefix in (("state", "both"), ("stale", "history")):
        given = gates[source][:, 1] / (1 - gates[source][:, 0]).clip(1e-8)
        for label, tag in (("reverse", "reverse"), ("class", "own")):
            alias = prefix + "_" + label
            own = estimate[source][tag]
            hit = (1 - own) * given
            gates[alias] = np.column_stack([own, hit, 1 - own - hit])
            for branch in branches:
                branch[alias] = branch[source]


def prices(cv, table, y):
    blank = np.empty((1, 0))
    order = np.zeros(len(y), int)
    return {name: jo.table(cv, x, order, y, blank)[:, 0] for name, x in table.items()}


def profile(rows, frame, z, y, flags, q):
    for name, mask in flags.items():
        if mask.sum() < 20:
            continue
        selected = {k: q[k][mask] for k in ("compact", "stock", "armor", "count", "form", "team", "clock", "both")}
        c.assess(
            rows,
            dict(r=z["r"][mask]),
            frame.iloc[mask],
            "slice",
            "win_" + name,
            y["win"][mask],
            selected,
            ["stock", "both"],
        )
    for model in ("compact", "stock", "form", "team", "clock", "both", "history"):
        value = q[model]
        for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.001)):
            m = (value >= lo) & (value < hi)
            if m.sum() < 10:
                continue
            ci = c.intervals(frame.iloc[m], np.ones(m.sum()), y["win"][m, None])
            rows.append(
                dict(
                    split="calibration",
                    scope=str(lo),
                    task="win",
                    model=model,
                    n=m.sum(),
                    forecast=value[m].mean(),
                    observed=y["win"][m].mean(),
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )


def examples(frame, z, y, times, stock, q):
    for feature, baseline in (("stock", "compact"), ("both", "stock"), ("history", "form")):
        shift = q[feature] - q[baseline]
        for outcome in ("own", "named", "trade"):
            for correctly in (True, False):
                pick = y[outcome] & (((shift > 0) == y["win"]) == correctly)
                if not pick.any():
                    continue
                i = np.flatnonzero(pick)[np.abs(shift[pick]).argmax()]
                f = frame.iloc[i]
                print(
                    "case",
                    feature,
                    outcome,
                    correctly,
                    f.pair,
                    f["map"],
                    f["round"],
                    z["tick"][i],
                    "jvb",
                    z["j"][i],
                    z["v"][i],
                    z["b"][i],
                    "kill shot hit death",
                    times["kill"][i],
                    z["shot"][i],
                    z["fire"][i],
                    times["death"][i],
                    "strength",
                    stock[i, -2:].round(2),
                    "p",
                    *[round(q[k][i], 3) for k in ("compact", "stock", "form", "clock", "both", "history")],
                    "win",
                    y["win"][i],
                )


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    pressure, times, clock = jo.outcomes(z, y)
    xx, keys = p.design(frame, z, x, cols, stats, items, pressure)
    base = xx[:, :13]
    designs, flags = strength(world, z, base)
    stock = designs["stock"]
    form = designs["form"]
    # Johannsenite's spare state and stale channels carry our augmented
    # clock variants. All output tables explicitly rename those channels.
    start_col = xx.shape[1]
    xx = np.column_stack([xx, form[:, 13:]])
    keys["state"] = np.r_[keys["duel"], np.arange(start_col, start_col + 2)]
    keys["stale"] = np.r_[keys["duel"], np.arange(start_col, xx.shape[1])]
    assert np.isfinite(xx).all()
    rows = []
    print("built", xx.shape, round(time.monotonic() - start, 2))
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        direct, estimate, branches, gates, group = jo.summarize(xx, keys, y, clock, cv)
        controls(estimate, branches, gates)
        shared = jo.shared(cv, xx, y, direct, estimate)
        raw = prices(cv, designs, y["win"])
        np.testing.assert_allclose(raw["compact"], shared["compact"])
        raw.update(motion=shared["motion"], direct=shared["direct_duel"])
        c.assess(rows, z, frame, s, "win", y["win"], raw, ["stock", "form", "armor"])
        for i, task in enumerate(("own", "named")):
            pred = dict(
                clock=gates["duel"][:, i],
                both=gates["state"][:, i],
                history=gates["stale"][:, i],
                reverse=gates["reverse"][:, i],
                wrong=gates["wrong"][:, i],
                both_reverse=gates["both_reverse"][:, i],
                both_class=gates["both_class"][:, i],
                history_reverse=gates["history_reverse"][:, i],
                direct=direct["duel"][task],
            )
            c.assess(rows, z, frame, s, task, y[task], pred, ["both", "history"])
        for kind in ("pair", "balance"):
            old, _, _ = jo.price(cv, base, y, 64, kind, direct, estimate, branches, gates, group)
            fresh, forecasts, truth = jo.price(cv, stock, y, 64, kind, direct, estimate, branches, gates, group)
            recent, _, _ = jo.price(cv, form, y, 64, kind, direct, estimate, branches, gates, group)
            stage = dict(
                clock=forecasts["duel"],
                both=forecasts["state"],
                history=forecasts["stale"],
                reverse=forecasts["reverse"],
                wrong=forecasts["wrong"],
                both_reverse=forecasts["both_reverse"],
                both_class=forecasts["both_class"],
                history_reverse=forecasts["history_reverse"],
                direct=forecasts["marginal"],
                simple=forecasts["simple"],
            )
            c.assess(rows, z, frame, s, kind, truth, stage, ["both", "history"])
            q = {
                tag: raw[tag]
                for tag in ("compact", "motion", "direct", "stock", "form", "kit", "armor", "count", "team")
            }
            q.update(
                old=old["duel"],
                clock=fresh["duel"],
                both=fresh["state"],
                reverse=fresh["reverse"],
                wrong=fresh["wrong"],
                pooled=fresh["pooled"],
                marginal=fresh["marginal"],
                category=fresh["class"],
                history=recent["stale"],
                history_price=recent["duel"],
                both_reverse=fresh["both_reverse"],
                both_class=fresh["both_class"],
                history_reverse=recent["history_reverse"],
                history_class=recent["history_class"],
            )
            c.assess(rows, z, frame, s, "win_" + kind, y["win"], q, ["both", "clock", "history"])
            if s == "strict" and kind == "pair":
                profile(rows, frame, z, y, flags, q)
                examples(frame, z, y, times, stock, q)
            print(s, kind, {k: round(float(np.mean((v - y["win"]) ** 2)), 6) for k, v in q.items()})
        print(s, round(time.monotonic() - start, 1))
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print("time", round(time.monotonic() - start, 1), len(out))


def study(world, frame, z, x, cols, y, stats, items):
    for dest in (FILE, REPORT):
        evaluate(
            world,
            frame.copy(),
            {k: v.copy() for k, v in z.items()},
            x.copy(),
            cols,
            y.copy(),
            stats.copy(),
            items.copy(),
            dest,
        )
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *j.weapons(pack[1], pack[2]))


if __name__ == "__main__":
    main()
