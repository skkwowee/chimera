"""Sumac. Development-only player histories and current purchase assignments.

Completed rounds within the same side block only. The step channel records
emissions, not perception. Series intervals condition on the candidate and
predictions. They do not adjust for extensive development screening or refits.
Positive Brier deltas indicate improvements.
"""

import numpy as np
import pandas as pd
from alderbuy16 import pooled as alder
from beechstart16 import diff, roster_history, spread, team, total
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT, development
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from tidetail16 import intervals
from zephyrflow16 import calibrate


def events(g):
    n = len(g["rr"])
    d = development()[0]
    a = g["first"]
    refs = d.groupby(["series", "demo", "round"]).indices
    ids = np.array(
        [min(refs[key]) for key in g["frame"].iloc[a][["series", "demo", "round"]].itertuples(index=False, name=None)]
    )
    e = np.load(OUT / "popfire-local.npz")["events"]
    row = pd.Index(ids).get_indexer(e[:, 0])
    assert (row >= 0).all()
    tick = e[:, 1]
    attacker = e[:, 2]
    victim = e[:, 3]
    gun = e[:, 4] == 1
    death = e[:, 5] == 1
    opp = (attacker >= 0) & (victim >= 0) & (attacker // 5 != victim // 5)
    damage = (e[:, 5] == 0) & opp & (e[:, 6] > 0)
    injury = damage & gun
    step = (e[:, 5] == 3) & (attacker >= 0)
    discharge = (e[:, 5] == 2) & gun & (attacker >= 0)
    bounds = np.zeros((n, 2), int)
    ff = g["frame"].iloc[a]
    for (ser, demo), loc in ff.groupby(["series", "demo"]).indices.items():
        key = f"{ser}_{demo}"
        t = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        bounds[loc] = t[g["rr"][loc] - 1]
    freeze, finish = bounds.T
    assert ((tick >= freeze[row]) & (tick <= finish[row])).all()

    def first(mask, *fields):
        ans = np.full((n,) + (10,) * len(fields), np.inf)
        index = (row[mask],) + tuple(x[mask] for x in fields)
        np.minimum.at(ans, index, tick[mask])
        return ans

    def count(mask, field=attacker, amount=None):
        ans = np.zeros((n, 10))
        np.add.at(ans, (row[mask], field[mask]), 1 if amount is None else amount[mask])
        return ans

    end = first(death, victim)
    firstkill = first(death)
    firsthit = first(injury)
    assert np.array_equal(end < np.inf, g["log"][5])
    # Team step emission counts in past rounds. The opening phase starts
    # at the very first opposing firearm hit, even if it wasn't fatal.
    start = firsthit[row]
    close = firstkill[row] + 192
    opening = (tick >= start) & (tick <= close)
    raw = dict(
        tempo=count(step & opening),
        active=count(step & (tick < firstkill[row])),
        lead=count(step & (tick < start)),
        steps=count(step),
        shoot=count(discharge & (tick < firstkill[row])),
        shots=count(discharge & opening),
        early=count(step & (tick < freeze[row] + 25 * 64)),
        tail=count(step & (tick >= freeze[row] + 60 * 64)),
        later=count(step & (tick > close)),
        injury=count(step & (tick >= start) & (tick <= start + 192)),
        tight=count(step & (tick >= firstkill[row]) & (tick <= close)),
        immediate=count(step & (tick >= firstkill[row] - 192) & (tick < firstkill[row])),
        prior=count(step & (tick >= start - 192) & (tick < start)),
        after=count(step & (tick > close) & (tick <= close + 192)),
        future=count(step & (tick >= start + 192) & (tick <= close + 192)),
        earlier=count(step & (tick >= start - 192) & (tick <= close - 192)),
        before=count(step & opening & (tick < firstkill[row])),
        head=count(step & (tick < firstkill[row]) & (tick >= firstkill[row] - 320)),
        first=count(step & (tick < firstkill[row]) & (tick < freeze[row] + 25 * 64)),
        forced=count(step & opening & np.isfinite(firstkill[row])),
        orderly=count(step & opening & (firsthit[row] <= firstkill[row])),
        capped=count(step & opening & (tick <= start + 384)),
    )
    for sec in (1, 2, 4, 5):
        raw["follow" + str(sec)] = count(step & (tick >= start) & (tick <= firstkill[row] + sec * 64))
    # Risk sets: seconds each player remained alive in that phase.
    limit = np.minimum(end, finish[:, None] + 1)
    raw["uptime"] = np.maximum(0, np.minimum(limit, firstkill[:, None]) - freeze[:, None]) / 64
    raw["risk"] = np.maximum(0, np.minimum(limit, firstkill[:, None] + 193) - firsthit[:, None]) / 64
    raw["live"] = end > firstkill[:, None]
    # Prior health damage within 2 s after any teammate death. Distinct
    # opponents, earlier damage and damage to the killer are separated.
    who = np.arange(10) // 5
    ally = (who[:, None] == who) & ~np.eye(10, dtype=bool)
    killer = np.full((n, 10), -1)
    k = death & opp
    killer[row[k], victim[k]] = attacker[k]
    for mask, name in ((injury, ""), (damage, "all_"), (death & opp, "kill_"), (discharge, "gun_"), (step, "move_")):
        ix = np.flatnonzero(mask)
        r = row[ix]
        t = tick[ix]
        player = attacker[ix]
        target = victim[ix]
        mates = ally[player]
        dt = t[:, None] - end[r]
        window = (dt > 0) & (dt <= 128) & mates
        lost = window.any(1)
        link = (window & (killer[r] == target[:, None])).any(1)
        caught = (window & (killer[r] >= 0)).any(1)
        exposure = mates & (dt >= -128) & (dt < 0)
        lagged = mates & (dt > 128) & (dt <= 256)
        amount = np.ones(len(ix)) if name in ("kill_", "move_", "gun_") else e[ix, 6] / 100
        for tag, v in dict(
            reply=lost,
            direct=link,
            other=lost & ~link,
            lag=lagged.any(1),
            before=exposure.any(1),
            alone=lost & ((mates & (dt > 0)).sum(1) == 4),
            casualty=caught,
            whole=lost & (t < end[r, player]),
            immediate=lost & (window & (dt <= 32)).any(1),
            after=lost & ~(window & (dt <= 32)).any(1),
            narrow=(mates & (dt > 0) & (dt <= 64)).any(1),
            wide=(mates & (dt > 0) & (dt <= 192)).any(1),
            opp=((who[player, None] != who) & (dt > 0) & (dt <= 128)).any(1),
        ).items():
            z = np.zeros((n, 10))
            np.add.at(z, (r[v], player[v]), amount[v])
            raw[name + "post_" + tag] = z
    assert (raw["tempo"] <= raw["steps"]).all()
    raw["post_weak"] = count(injury & (tick <= freeze[row] + 25 * 64), attacker, e[:, 6]) / 100
    raw["post_late"] = count(injury & (tick > freeze[row] + 60 * 64), attacker, e[:, 6]) / 100
    raw["early_exit"] = firstkill[:, None] < freeze[:, None] + 25 * 64
    g["events"] = (e, row, freeze, finish, end, firstkill, None)
    return raw


def features(g, raw):
    i, j, keep, gap, past, died, kills, deal, shots, won = g["log"]
    m = len(g["rr"])
    gun = g["premium"]

    def bank(array, span=4, lag=0, phase=keep):
        mask = phase & (gap > lag) & (gap <= lag + span)
        return past(array, mask) / (6 + np.bincount(i, mask.astype(float), minlength=m))[:, None]

    def tempo(key="tempo", span=4, lag=0, mult=1.0):
        return -0.003 * total(bank(raw[key] * mult, span, lag))

    def reply(key="post_reply", span=4, lag=0, mult=1.0):
        return 0.06 * total(bank(raw[key] * mult, span, lag))

    def roles(key="active", span=2, lag=0, who=gun, mult=1.0):
        prior = bank(raw[key] * mult, span, lag)
        return 0.004 * total((prior - spread(team(prior).mean(2))) * who)

    t = tempo()
    q = reply()
    p = roles()
    joint = t + q + p
    d = dict(
        joint=joint,
        tempo=t,
        reply=q,
        roles=p,
        steps=t + p,
        team=t + q,
        rest=p + q,
        reverse=-joint,
        half=0.5 * joint,
        heavy=1.5 * joint,
        double=2 * joint,
        lag=tempo(lag=1) + reply(lag=1) + roles(lag=1),
        lag_role=t + q + roles(lag=1),
        lag_step=tempo(lag=1) + q + p,
        lag_reply=t + reply(lag=1) + p,
        old=tempo(lag=4) + reply(lag=4) + roles(lag=2),
        clock=t + q + roles("early"),
        age=tempo("risk") + q + roles("uptime"),
        pace=tempo("steps") + q + roles("steps"),
        exposure=tempo("risk") + q + p,
    )
    for k in range(1, 5):
        d["swap" + str(k)] = t + q + roles(who=np.roll(team(gun), k, axis=2).reshape(-1, 10))
    d["wrong"] = d["swap1"]
    for key in (
        "injury",
        "tight",
        "immediate",
        "before",
        "prior",
        "after",
        "later",
        "future",
        "earlier",
        "forced",
        "orderly",
        "capped",
        "follow1",
        "follow2",
        "follow4",
        "follow5",
        "early",
        "active",
        "tail",
        "shots",
    ):
        d["screen_" + key] = tempo(key) + q + p
    for key in (
        "direct",
        "other",
        "casualty",
        "lag",
        "before",
        "whole",
        "narrow",
        "wide",
        "immediate",
        "after",
        "opp",
        "alone",
    ):
        d["reply_" + key] = t + reply("post_" + key) + p
    for key in ("all", "kill", "move", "gun"):
        d[key + "_reply"] = t + reply(key + "_post_reply", mult=0.1 if key in ("move", "gun") else 1) + p
    for k in ("early", "shoot", "lead", "first", "head", "uptime", "later", "steps", "tempo", "tail"):
        d["role_" + k] = t + q + roles(k)
    for k, v in dict(
        weak=~gun,
        body=g["gear0"] / 5000,
        prior=g["survive"],
        current=g["carry"],
        death=~g["survive"],
        bank=g["cash"] / 5000,
    ).items():
        d["use_" + k] = t + q + roles(who=v)
    for k in (1, 2, 3, 4, 5, 6):
        d["span" + str(k)] = tempo(span=k) + reply(span=k) + roles(span=k)
    for k, mat in dict(cheap=g["gear0"] < 3000, armed=gun, loss=~won, dead=died, lasting=~died).items():
        d["slice_" + k] = tempo(mult=mat) + reply(mult=mat) + roles(mult=mat)
    early = -reply("post_weak", mult=g["gear0"] < 3000)
    late = -roles("post_late", span=4, mult=20)
    d.update(
        eco=early, late=late, broad=joint + late + early, adaptive=joint + late, quick=joint + early, cost=early + late
    )
    d["joint_center"] = joint
    d["broad_center"] = d["broad"]
    for k in range(1, 5):
        partner = np.roll(team(gun), k, axis=2).reshape(-1, 10)
        d[f"broad_swap{k}"] = d[f"swap{k}"] + early - roles("post_late", span=4, mult=20, who=partner)
    d["broad_lag"] = (
        d["lag"] - reply("post_weak", lag=1, mult=g["gear0"] < 3000) - roles("post_late", span=4, lag=1, mult=20)
    )
    d["broad_old"] = (
        d["old"] - reply("post_weak", lag=4, mult=g["gear0"] < 3000) - roles("post_late", span=4, lag=4, mult=20)
    )
    d["broad_wide"] = d["broad"] + q
    d["broad_clean"] = d["broad"] - q + reply("post_whole")
    d["broad_direct"] = d["broad"] - q + reply("post_direct")
    d["broad_other"] = d["broad"] - q + reply("post_other")
    d["broad_before"] = d["broad"] - q + reply("post_before")
    d["broad_role"] = d["broad"] - p
    d["broad_time"] = d["broad"] - t
    d["broad_reply"] = d["broad"] - q
    d["broad_gun"] = d["broad"] - t - p + tempo("shots") + roles("shoot")
    d["broad_lead"] = d["broad"] - p + roles("lead")
    d["broad_cover"] = d["broad"] - t + tempo("capped")
    d["broad_forced"] = d["broad"] - t + tempo("forced")
    d["broad_low"] = d["broad"] - t + tempo("before")
    d["broad_retreat"] = d["broad"] - t + tempo("after")
    d["broad_clock"] = d["broad"] - t - p + tempo("risk") + roles("uptime")
    for label, u in dict(joint=joint, broad=d["broad"]).items():
        d[label + "_half"] = u * 0.5
        d[label + "_high"] = u * 1.5
        d[label + "_double"] = u * 2
        d[label + "_cap"] = np.clip(u, -0.04, 0.04)
        d[label + "_protect"] = u * (~g["critical"][g["first"]])
    g["coverage"] = bank((raw["steps"].sum(1) > 0)[:, None] * np.ones_like(gun))[:, 0] > 0
    d["patience"] = d["broad"] * 0.75
    for k, v in list(d.items()):
        if k.startswith(("broad_", "swap", "lag_", "reply_")) or k in (
            "joint",
            "steps",
            "team",
            "tempo",
            "roles",
            "reply",
            "cost",
            "old",
            "lag",
            "adaptive",
            "quick",
        ):
            d["x2_" + k] = 2 * v
    for tag, v in dict(tempo=t, roles=p, reply=q, late=late, eco=early).items():
        d["skip_" + tag] = 2 * (d["broad"] - v)
    d["x2_broad_before"] = 2 * d["broad_before"]
    d["shift_contact"] = 2 * (d["broad"] - t + tempo("earlier"))
    d["shift_back"] = 2 * (d["broad"] - t + tempo("future"))
    d["sameclock"] = 2 * (d["broad"] - t + tempo("injury"))
    d["postclock"] = 2 * (d["broad"] - t + tempo("tight"))
    d["priorclock"] = 2 * (d["broad"] - t + tempo("immediate"))
    d["mature"] = 2 * d["broad"] * (g["rr"] <= 18)
    d["firstonly"] = 2 * d["broad"] * (g["rr"] <= 12)
    d["critical"] = 2 * d["broad"] * (~g["critical"][g["first"]])
    act = raw["active"]
    opportunity = raw["uptime"]
    pace = act / np.maximum(opportunity, 1) * 20
    normalized = bank(pace, 2)
    rel = 0.004 * total((normalized - spread(team(normalized).mean(2))) * gun)
    d["normalized"] = 2 * (d["broad"] - p + rel)
    for k in range(1, 5):
        partner = np.roll(team(gun), k, axis=2).reshape(-1, 10)
        d["move_swap" + str(k)] = 2 * (d["broad"] - p + roles(who=partner))
        d["late_swap" + str(k)] = 2 * (d["broad"] - late - roles("post_late", span=4, mult=20, who=partner))
    for k in ("broad", "joint"):
        d[k + "_scale25"] = d[k] * 2.5
        d[k + "_scale30"] = d[k] * 3.0
        d[k + "_scale40"] = d[k] * 4.0
    d["step_lag"] = 2 * (d["broad"] - p + roles(lag=1))
    d["step_prior"] = 2 * (d["broad"] - p + roles(lag=2))
    d["step_short"] = 2 * (d["broad"] - p + roles(span=1))
    d["step_first"] = 2 * (d["broad"] - p + roles("first"))
    d["step_all"] = 2 * (d["broad"] - p + roles("steps"))
    d["step_long"] = 2 * (d["broad"] - p + roles(span=4))
    d["step_team"] = 2 * (d["broad"] - p + 0.004 * total(bank(act, 2)) * team(gun).mean((1, 2)))
    for tag, mat in dict(
        start=g["gear0"] / 5000, earlier=past(gun, keep & (gap == 1)), steady=gun & g["survive"], other=~gun
    ).items():
        d["assign_" + tag] = 2 * (d["broad"] - p + roles(who=mat))
    return d


def verify(g, features):
    """Independent round recurrence on event rows, indexing before updating."""
    e, row, start, finish, end, opening, _ = g["events"]
    previous = []
    contributions = []
    order = np.argsort(row, kind="stable")
    cuts = np.searchsorted(row[order], np.arange(len(start) + 1))
    t = np.arange(10)
    team = t // 5
    expected = []
    step_history = []
    signed = np.where(team == 0, 1.0, -1.0)
    for k in range(len(start)):
        if not k or g["code"][k] != g["code"][k - 1] or g["phase"][k] != g["phase"][k - 1]:
            previous = []
        value = 0.0
        if previous:
            assert g["rr"][k - 1] < g["rr"][k]
            for j in previous:
                mid, activity, reply, weak, late = contributions[j]
                value += (-0.003 * mid + 0.06 * (reply - weak)) / (6 + len(previous))
                current = g["premium"][k].astype(float)
                current[:5] -= current[:5].mean()
                current[5:] -= current[5:].mean()
                value -= 0.08 * ((late * current) @ signed) / (6 + len(previous))
                if k - j <= 2:
                    value += 0.004 * ((activity * current) @ signed) / (6 + min(len(previous), 2))
        expected.append(value)
        evt = e[order[cuts[k] : cuts[k + 1]]]
        step = evt[(evt[:, 5] == 3) & (evt[:, 2] >= 0)]
        injuries = evt[
            (evt[:, 5] == 0)
            & (evt[:, 4] == 1)
            & (evt[:, 6] > 0)
            & (evt[:, 2] >= 0)
            & (evt[:, 3] >= 0)
            & (evt[:, 2] // 5 != evt[:, 3] // 5)
        ]
        initial = injuries[:, 1].min() if len(injuries) else np.inf
        firstdeath = np.min(end[k])
        active = step[step[:, 1] < firstdeath, 2]
        tempo = step[(step[:, 1] >= initial) & (step[:, 1] <= firstdeath + 192), 2]
        recent = 0.0
        cheap = 0.0
        late = np.zeros(10)
        for _, tick, u, _, _, _, amount in injuries:
            others = (team == team[u]) & (t != u)
            if np.any((end[k, others] < tick) & (end[k, others] >= tick - 128)):
                recent += signed[u] * amount / 100
            if g["gear0"][k, u] < 3000 and tick - start[k] <= 1600:
                cheap += signed[u] * amount / 100
            if tick - start[k] > 3840:
                late[u] += amount / 100
        contributions.append((signed[tempo].sum(), np.bincount(active, minlength=10), recent, cheap, late))
        step_history.append(len(step))
        previous = (previous + [k])[-4:]
    np.testing.assert_allclose(expected, features["broad"], atol=1e-9)
    g["step_count"] = np.array(step_history)


def fit(g, z, d, s):
    """Outer training only. Estimate economy offsets and winner price."""
    first = g["first"]
    inv = g["idx"]
    m = g["rr"]
    y = g["y"][first]
    i, j, keep, gap, _, died, *_ = g["log"]
    gear = g["gear0"]
    cash = g["cash"]
    premium = g["premium"]
    hp = g["hp"][first]
    size = g["live"][first]
    score = g["lead"][first]

    def net(v):
        return team(v).sum(2)

    def prior(v, k):
        return np.bincount(i, v[j] * (gap <= k) * keep, minlength=len(first))

    stock = net(gear) / 25000
    money = net(cash) / 25000
    buy = diff(stock)
    rich = diff(money)
    count = net(premium) / 5
    balance = diff(count)
    body = np.c_[
        np.ones(len(m)),
        stock,
        money,
        count,
        buy,
        buy**2,
        buy**3,
        rich,
        balance,
        diff(net(hp)) / 100,
        diff(net(size)),
        diff(net(g["freeze"][:, :, 12])),
        net(g["freeze"][:, :, 10]) / 5,
        team(gear).std(2) / 5000,
        np.isin(m, [13, 1]),
        m > 12,
        m / 12,
        score / 6,
        g["critical"][first],
    ]
    trends = np.column_stack(
        [prior(v, k) / np.sqrt(k) for v in (y - 0.5, buy, rich, balance, diff(net(~died)) / 5) for k in (1, 2, 4)]
    )
    # Match Alderbuy's main controls without any held prediction in fitting.
    prior = g["alder"]
    current = np.c_[body, trends, 10 * prior["bridge"], 10 * prior["out_incl"]]
    results = {}

    def ridge(x, y, mask, penalty=4):
        a = x[mask]
        reg = np.eye(a.shape[1]) * penalty
        reg[0, 0] = 0
        return np.linalg.solve(a.T @ a + reg, a.T @ y[mask])

    terms = (
        "joint",
        "broad",
        "broad_swap1",
        "broad_swap2",
        "broad_swap3",
        "broad_swap4",
        "broad_lag",
        "broad_old",
        "broad_role",
        "broad_time",
        "broad_reply",
        "adaptive",
        "quick",
        "broad_clock",
        "broad_direct",
        "broad_other",
        "broad_before",
        "broad_lead",
        "broad_clean",
        "broad_forced",
        "wrong",
        "lag",
        "team",
        "steps",
        "roles",
        "tempo",
        "reply",
        "cost",
    )
    for train, test in zip(*z["flags"][s], strict=True):
        if not test.any():
            continue
        use = train[first]
        hold = test[first]
        assert np.array_equal(use[inv], train) and np.array_equal(hold[inv], test)
        assert not np.intersect1d(g["frame"].series[train], g["frame"].series[test]).size

        def record(name, p, hold=hold):
            if name not in results:
                results[name] = np.full(len(m), np.nan)
            results[name][hold] = p[hold]

        base = current @ ridge(current, y, use)
        for key in terms:
            v = d[key]
            ctx = np.c_[current, 10 * v]
            b = ridge(ctx, y, use)
            record("fit_" + key, ctx @ b - base)
            multiplier = np.clip(10 * b[-1], 0, 2)
            record("scaled_" + key, multiplier * v)
            record("center_" + key, multiplier * (v - v[use].mean()))
        # Identical controls with held tilts residualized against the
        # same training-only equipment, score and roster covariates.
        for key in (
            "broad",
            "broad_swap1",
            "broad_swap2",
            "broad_swap3",
            "broad_swap4",
            "broad_lag",
            "broad_old",
            "broad_role",
            "broad_time",
            "broad_reply",
            "adaptive",
            "quick",
            "joint",
            "broad_direct",
            "broad_other",
            "broad_before",
            "broad_cover",
            "broad_clock",
            "broad_gun",
            "broad_clean",
            "broad_forced",
            "move_swap1",
            "late_swap1",
            "normalized",
            "shift_contact",
        ):
            v = d[key]
            if key in ("move_swap1", "late_swap1", "normalized", "shift_contact"):
                v = v * 0.5
            for family, x in dict(demean=v - v[use].mean(), net=v - current @ ridge(current, v, use)).items():
                record(family + "_" + key + "_control", 2 * x)
        for tag, mask in dict(early=m <= 12, balanced=abs(buy) < 0.2, general=m > 0).items():
            for key in ("joint", "broad"):
                v = d[key]
                factor = np.clip(10 * ridge(np.c_[current, 10 * v], y, use & mask)[-1], 0, 2)
                record(key + "_" + tag, factor * (v - v[use & mask].mean()))
                if tag == "general":
                    record(key + "_intercept", np.full(len(m), v[use].mean()))
                    record(key + "_mult", np.full(len(m), factor))
                    record(key + "_residual", v - current @ ridge(current, v, use))
                    record(key + "_demean", v - v[use].mean())
                if tag == "early":
                    record(key + "_start", factor * v)
        for name, keys in dict(
            split=("tempo", "roles", "reply", "eco", "late"), two=("joint", "cost"), three=("tempo", "roles", "reply")
        ).items():
            ctx = np.c_[current, 10 * np.column_stack([d[k] for k in keys])]
            record(name, ctx @ ridge(ctx, y, use) - base)
    for name in ("broad", "joint"):
        results["center2_" + name] = 2 * (d[name] - results[name + "_intercept"])
        results["clean2_" + name] = 2 * results[name + "_residual"]
    available = g["coverage"]
    results["available"] = results["clean2_broad"] * available
    results["steady"] = results["clean2_broad"] * (~g["critical"][first])
    results["clean_half"] = results["clean2_broad"] * 0.75
    results["clean_high"] = results["clean2_broad"] * 1.25
    results["clean_cap"] = np.clip(results["clean2_broad"], -0.06, 0.06)
    return results


def score(g, z, s, d, policy):
    ix = z["flags"][s][1].any(0)
    r = g["r"][ix]
    inv = g["idx"][ix]
    flow = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
    p = load(f"alderblend-{s}-{policy}", r, "both")[0]

    def apply(p, q):
        return np.clip(p + 4 * p * (1 - p) * q[inv], flow[:, 3], 1 - flow[:, 2])

    out = {k: apply(p, v) for k, v in d.items() if not k.endswith(("_mult", "_intercept"))}
    out["both"] = p
    for name, source, key in (
        ("spruce", "spruceblend", "center"),
        ("parent", "alderblend", "simple"),
        ("inventory", "alderblend", "history"),
        ("maple", "mapleblend", "both"),
    ):
        base = load(f"{source}-{s}-{policy}", r, key)[0]
        out[name] = base
        out[name + "_scored"] = apply(base, d["broad_double"])
    return out


def evaluate(rows, s, policy, scope, f, y, bank, tests, w, task="win"):
    w = w / w.sum()
    code = pd.factorize(f.series)[0]
    demo = f.groupby(["series", "demo"]).ngroup().to_numpy()
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    if code.max() < 2:
        return
    terms = sorted(set(k for pair in tests for k in pair))
    values = {k: np.square(y - bank[k]) for k in terms}
    delta = np.column_stack([values[a] - values[b] for a, b in tests])
    ci = intervals(f, w, delta)
    cal = {k: calibrate(y, bank[k], w) for k in terms}
    for pos, (k, q) in enumerate(tests):
        diff = delta[:, pos]
        keep = np.abs(bank[q] - bank[k]) > 1e-8
        contrib = np.bincount(demo, w * diff)
        mass = np.bincount(demo, w)
        tail = np.argsort(-contrib)[3:]
        baseline = cal[k]
        model = cal[q]
        rows.append(
            dict(
                split=s,
                policy=policy,
                task=task,
                scope=scope,
                ref=k,
                model=q,
                n=len(f),
                rounds=len(np.unique(rd)),
                demos=len(mass),
                series=code.max() + 1,
                changed=keep.sum(),
                changed_rounds=len(np.unique(rd[keep])),
                base=w @ values[k],
                score=w @ values[q],
                gain=w @ diff,
                low=ci["series_low"][pos],
                high=ci["series_high"][pos],
                up=ci["series_up"][pos],
                demo_up=(contrib > 0).sum(),
                drop3=contrib[tail].sum() / max(1e-12, mass[tail].sum()),
                neff=1 / (np.bincount(rd, w) ** 2).sum(),
                obs=w @ y,
                base_mean=baseline["mean"],
                mean=model["mean"],
                base_ece=baseline["ece10"],
                ece=model["ece10"],
            )
        )


def report(rows, g, s, policy, ix, b):
    inv = g["idx"][ix]
    f = g["frame"].iloc[ix].reset_index(drop=True)
    y = g["y"][ix]
    rr = g["rd"][ix]
    start = g["first"][inv] == np.flatnonzero(ix)
    full = g["live"][ix].sum(1) == 10
    clock = g["clock"][ix]
    balance = abs(total(g["gear0"])[inv]) <= 5000
    p = b["both"]
    masks = dict(
        all=rr > 0,
        opening=start,
        first_half=rr <= 12,
        prefix=rr <= 14,
        second=(rr >= 13) & (rr <= 24),
        late=(rr >= 19) & (rr <= 24),
        early=rr <= 6,
        front=(rr > 6) & (rr <= 12),
        full=full,
        loss=~full,
        close=abs(p - 0.5) < 0.1,
        balanced=balance,
        unequal=~balance,
        short=clock <= 25,
        long=clock > 25,
        clinch=g["critical"][ix],
        recorded=g["coverage"][inv],
        no_steps=~g["coverage"][inv],
        changed=np.isin(team(g["premium"]).sum(2)[inv], np.arange(1, 5)).any(1),
    )
    if s == "strict" and policy == "clock":
        for key in sorted(f["map"].unique()):
            masks["omit_" + key] = f["map"].to_numpy() != key
    for scope, m in masks.items():
        if (s != "strict" or policy == "review") and scope not in ("all", "opening", "first_half", "second", "late"):
            continue
        choices = [
            "joint",
            "broad",
            "broad_double",
            "fit_broad",
            "clean2_broad",
            "center2_broad",
            "available",
            "steady",
            "clean_half",
            "clean_high",
            "clean_cap",
        ]
        if scope == "all":
            choices += [
                "steps",
                "tempo",
                "roles",
                "reply",
                "cost",
                "wrong",
                "lag",
                "old",
                "double",
                "broad_high",
                "x2_broad_swap1",
                "x2_broad_lag",
                "x2_broad_old",
                "x2_broad_clock",
                "x2_broad_gun",
                "adaptive",
                "quick",
                "fit_joint",
                "split",
                "three",
                "two",
                "scaled_broad",
                "scaled_joint",
                "broad_residual",
                "broad_early",
                "broad_start",
            ]
            if s == "strict":
                choices += [
                    "broad_scale25",
                    "broad_scale30",
                    "broad_scale40",
                    "broad_cap",
                    "critical",
                    "normalized",
                    "center_broad",
                    "mature",
                    "firstonly",
                    "center_joint",
                ]
        checks = [("both", k) for k in choices]
        if scope == "all" or (s == "strict" and scope in ("opening", "first_half", "second")):
            alts = [
                "x2_broad_swap1",
                "x2_broad_lag",
                "x2_broad_old",
                "x2_broad_clock",
                "x2_broad_gun",
                "move_swap1",
                "late_swap1",
                "skip_tempo",
                "skip_roles",
                "skip_eco",
                "skip_late",
                "skip_reply",
                "broad",
                "double",
                "center2_broad",
                "clean2_broad",
            ]
            if scope == "all" and s == "strict":
                alts += [k for k in b if k.startswith(("x2_broad_", "move_swap", "late_swap", "step_", "assign_"))]
                alts += ["normalized", "shift_contact", "shift_back", "sameclock", "postclock", "priorclock"]
            checks.extend((k, "broad_double") for k in alts)
        if scope == "all":
            checks.extend(
                (k, "fit_broad")
                for k in (
                    "fit_broad_swap1",
                    "fit_broad_lag",
                    "fit_broad_old",
                    "fit_broad_role",
                    "fit_broad_time",
                    "fit_broad_reply",
                )
            )
            checks.extend((k, k + "_scored") for k in ("spruce", "parent", "inventory", "maple"))
        if scope == "all":
            for prefix, key in (("net", "clean2_broad"), ("demean", "center2_broad")):
                checks.extend(
                    (k, key)
                    for k in b
                    if k.startswith(prefix + "_") and k.endswith("_control") and k != prefix + "_broad_control"
                )
        checks = list(dict.fromkeys(checks))
        frame = f.iloc[m]
        terms = {k for pair in checks for k in pair}
        weights0 = weights(frame) if policy == "review" else np.ones(len(frame))
        evaluate(rows, s, policy, scope, frame, y[m], {k: b[k][m] for k in terms}, checks, weights0)


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    g = roster_history(z)
    g["alder"] = alder(g)
    raw = features(g, events(g))
    verify(g, raw)
    rows = []
    for s in z["flags"]:
        ix = z["flags"][s][1].any(0)
        r = g["r"][ix]
        d = {**raw, **fit(g, z, raw, s)}
        for policy in ("clock", "review"):
            b = score(g, z, s, d, policy)
            assert all(v.shape == r.shape and np.all((v >= 0) & (v <= 1)) for v in b.values())
            tmp = OUT / f"sumacbuy-{s}-{policy}-part-local.npz"
            np.savez(tmp, r=r, **b)
            tmp.replace(OUT / f"sumacbuy-{s}-{policy}-local.npz")
            report(rows, g, s, policy, ix, b)
    table = pd.DataFrame(rows)
    for field in ("n", "rounds", "demos", "series", "changed", "changed_rounds", "up", "demo_up"):
        table[field] = table[field].astype("Int64")
    table.to_csv(OUT / "sumacbuy.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
