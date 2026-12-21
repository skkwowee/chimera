"""Beech. Does an earlier economy cycle change the price of a new fight?

Development rounds only. Anonymous slots follow players within each half.
Start from Spruceblend Center and add 4p(1-p) times a signed round offset,
clipped to feasible bounds. Inspect the statistical adjustment rather than
interpreting any sign as a benefit from intentional losses or saving.

Premium refers to an AK, either M4 or AWP in inventory at freeze end.
A survivor has no recorded death by the official round end. Post-round
deaths, item drops, identical repurchases and transfers are not traced.
Same weapon type across starts is only a proxy for retained equipment.
Damage is credited opposing HP damage, all sources, through round end.
History resets each half and every three rounds of overtime. At most
four completed rounds feed the main offset. Each of Combo's four terms
is T minus CT and applies at all pauses beginning with the first observed
preplant one. For n previous rounds in this block capped at four:

1. Base adds .035 times the number of premium holders dying, divided
   by 6+n. Eco adds .08 times the number of survivors starting below
   3000 in equipment, divided by 6+n.
2. Same1 subtracts .025 times the difference in survivors repeating a
   premium type from the last round, divided by sqrt(1+abs(difference)).
3. Over the previous two rounds count premium starts with under 50
   credited damage by each player. Divide by 6 plus the number of
   these rounds, subtract the team mean, sum over players who died
   in the preceding round and now start premium, and multiply by .08.
   Together omits this term. Extra omits Eco.

Main_prefix fits two ridge regressions to one first available pause
per legal training round. Predict T win from resources, HP, numbers,
score and previous results, buy differences and surviving numbers
over one, two and four rounds. Compare to adding 10 times Combo as
one variable. Transfer the difference of held linear predictions
as a round offset. Do not train on held forecasts or outcomes.
The same procedure refits the controls. Wrong_combo cycles teammate
assignments, Old_combo lags history and Slot1..4 rotate only the
recipients of the last term. Expect_prefix estimates the offset
itself from the controls. Clean_prefix retains the unexplained part.
Augmented_only_simple excludes Same1 and lets all prior casualties
contribute to the low-damage term regardless of the current purchase.
Only_dead and Only_actor isolate this term on all prior casualties or
those currently premium. Only_swap rotates casualties within each team.
Only_prior counts low damage two rounds ago against deaths last round.
Only_last uses low damage and death in the same completed round.
Main_gear excludes recent result and equipment history. Transfer
uses only the fitted coefficient clipped to [-1,1] on the raw scale.

Clock weights pauses equally. Review balances series, rounds and pauses.
Drop3 reweights after dropping the three strongest demo contributions.
Positive gain lowers Brier. Series intervals condition on fixed predictions
and omit selection over hundreds of settings on overlapping development
panels. No independent confirmation, causal claim, or coaching advice.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT, development
from larchearly16 import LINK
from lindenstart16 import setup
from order16 import weights
from reefgrid16 import read as roster
from tidetail16 import intervals
from zephyrflow16 import calibrate


def team(x):
    return x.reshape(len(x), 2, 5)


def spread(x):
    return np.repeat(x, 5, axis=1)


def diff(x):
    return x[:, 0].astype(float) - x[:, 1]


def total(x):
    return diff(team(x).sum(2))


def roster_history(z):
    g = setup(z, np.ones(len(z["r"]), bool))
    r = g["r"]
    a = g["first"]
    rr = g["rd"][a]
    slots = z["ids"][a]
    n = len(a)
    # All events of a round are read ONLY as history at later rounds.
    d = development()[0]
    refs = d.groupby(["series", "demo", "round"]).indices
    ids = np.array(
        [min(refs[key]) for key in g["frame"].iloc[a][["series", "demo", "round"]].itertuples(index=False, name=None)]
    )
    assert len(np.unique(ids)) == len(refs) == n
    e = np.load(OUT / "popfire-local.npz")["events"]
    row = pd.Index(ids).get_indexer(e[:, 0])
    assert (row >= 0).all()
    died = np.zeros((n, 10), bool)
    kills = np.zeros((n, 10))
    deal = np.zeros_like(kills)
    shots = np.zeros_like(kills)
    death = e[:, 5] == 1
    assert np.all(e[death, 3] >= 0)
    died[row[death], e[death, 3]] = True
    opp = (e[:, 2] >= 0) & (e[:, 3] >= 0) & (e[:, 2] // 5 != e[:, 3] // 5)
    for array, mask, value in (
        (kills, death & opp, np.ones(len(e))),
        (deal, (e[:, 5] == 0) & opp, e[:, 6]),
        (shots, (e[:, 5] == 2) & (e[:, 4] == 1) & (e[:, 2] >= 0), np.ones(len(e))),
    ):
        np.add.at(array, (row[mask], e[mask, 2]), value[mask])
    first = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r[a], 0].astype(float)
    gear = first[:, :, 2]
    cash = first[:, :, 3]
    premium = first[:, :, 12:16].sum(2) > 0

    main = first[:, :, 12:16]
    won = (g["y"][a, None] > 0) == (np.arange(10) < 5)
    i, j = np.where(g["past"])
    same = g["orient"][i, j] == 1
    phase = np.where(rr <= 24, (rr - 1) // 12, 2 + (rr - 25) // 3)
    keep = phase[i] == phase[j]
    ix = np.arange(10)
    previous = np.where(same[:, None], ix, (ix + 5) % 10)
    assert np.all(slots[i] == slots[j[:, None], previous])
    gap = rr[i] - rr[j]
    assert np.all((gap > 0) & (g["code"][i] == g["code"][j]))

    def past(x, mask):
        out = np.zeros((n, 10))
        np.add.at(out, i, x[j[:, None], previous] * mask[:, None])
        return out

    last = (gap == 1) & keep
    survive = past(~died, last) > 0
    saved = survive & (past(~won, last) > 0)
    carry = (sum(past(main[:, :, k], last) * main[:, :, k] for k in range(4)) > 0) & survive
    hero = (spread(team(premium).sum(2)) == 1) & premium
    g.update(
        log=(i, j, keep, gap, past, died, kills, deal, shots, won),
        freeze=first,
        survive=survive,
        saved=saved,
        carry=carry,
        premium=premium,
        hero=hero,
        rr=rr,
        gear0=gear,
        cash=cash,
        phase=phase,
    )
    return g


def verify(g, d):
    # Independent streaming reconstruction. Read the event history only
    # after posting all current values for that round.
    first = g["first"]
    _, _, _, _, _, died, _, dealt, _, _ = g["log"]
    gear = g["gear0"]
    who = g["premium"]
    classes = g["freeze"][:, :, 12:16]
    signed = np.r_[np.ones(5), -np.ones(5)]
    expected = np.zeros(len(first))
    for k, code in enumerate(g["code"]):
        if k == 0 or g["code"][k - 1] != code or g["phase"][k - 1] != g["phase"][k]:
            prev = []
        if prev:
            assert g["rr"][prev[-1]] + 1 == g["rr"][k]
            same = (classes[k] * classes[prev[-1]]).sum(1) > 0
            v = (same & ~died[prev[-1]]) @ signed
            shift = -0.025 * v / np.sqrt(1 + abs(v))
            prior = prev[-4:]
            loss = (who[prior] & died[prior]).sum(0)
            weak = ((gear[prior] < 3000) & ~died[prior]).sum(0)
            shift += ((0.035 * loss + 0.08 * weak) @ signed) / (6 + len(prior))
            recent = prev[-2:]
            low = (who[recent] & (dealt[recent] < 50)).sum(0).astype(float)
            for l in (slice(None, 5), slice(5, None)):
                low[l] -= low[l].mean()
            shift += 0.08 * (low * (who[k] & died[prev[-1]])) @ signed / (6 + len(recent))
            expected[k] = shift
        prev.append(k)
    np.testing.assert_allclose(expected[g["idx"]], d["combo"], atol=1e-10)


def price_history(g, z):
    i, j, keep, gap, past, died, kills, deal, shots, won = g["log"]
    n = len(g["first"])
    inv = g["idx"]
    premium = g["premium"]
    value = g["gear0"]
    cash = g["cash"]
    carry = g["carry"]
    survive = g["survive"]
    main = g["freeze"][:, :, 12:16]
    effect = dict()

    def put(k, v):
        effect[k] = v[inv]

    def roll(v, m):
        return np.bincount(i, v[j] * m, minlength=n)

    def normalize(v, m):
        return 0.035 * roll(total(v), m) / (6 + np.bincount(i, m.astype(float), minlength=n))

    standard = keep & (gap <= 4)

    def swap(v):
        return np.roll(team(v), 1, axis=2).reshape(-1, 10)

    team_equipment = spread(team(premium).mean(2))
    opponents = spread(team(premium).mean(2)[:, ::-1])
    rich = value >= 4000
    bad = ~won
    for tag, values in dict(
        base=premium * died,
        swapped=swap(premium) * died,
        team=team_equipment * died,
        excess=(premium - team_equipment) * died,
        opponent=opponents * died,
        kill=premium * kills,
        expensive=rich * died,
        any=died,
        funds=value / 5000 * died,
        kept=premium * ~died,
        all=premium,
        spend=value / 5000,
        cheap=(~rich) & died,
        unarmed=(~premium) & died,
        streak=won / 5,
        armor=g["freeze"][:, :, 1] / 100 * died,
        disposable=(cash < 500) * died,
        lose=premium & died & bad,
        dead_win=premium & died & won,
        stranded=premium & ~died & bad,
        star=died & g["hero"],
        hero=g["hero"],
        ak=(main[:, :, 1] > 0) & died,
        sniper=(main[:, :, 0] > 0) & died,
        m4=(main[:, :, 2:].sum(2) > 0) & died,
        rifle=(main[:, :, 1:].sum(2) > 0) & died,
        force=premium & died & (cash < 500),
        missed=premium & died & (kills == 0),
        early=premium & died & (shots < 4),
        silent=premium & died & (shots == 0),
        low=premium & died & (deal < 50),
        frag=premium & died & (kills > 0),
        against=premium & died & (opponents >= 0.6),
        over=premium & died & (opponents < 0.6),
        self=carry & died,
        spare=premium & died & (cash >= 500),
        cross=(main[:, :, 1] > 0) * (np.arange(10) >= 5) + (main[:, :, 2:].sum(2) > 0) * (np.arange(10) < 5),
    ).items():
        put(tag, normalize(values, standard))
    for tag, mask in dict(
        same=keep,
        half=gap <= 4,
        all=gap > 0,
        skip=keep & (gap > 1) & (gap <= 5),
        earlier=keep & (gap > 4) & (gap <= 8),
        old=keep & (gap > 4),
        last=keep & (gap == 1),
        recent=keep & (gap <= 2),
        five=keep & (gap <= 5),
        decay=keep * 2.0 ** (-(gap - 1) / 3),
        pre=keep & (gap <= 3),
        window=keep & (gap <= 6),
    ).items():
        put("time_" + tag, normalize(premium & died, mask))
    count = 6 + np.bincount(i, (keep & (gap <= 2)).astype(float), minlength=n)
    prev = past(premium & (deal < 50), keep & (gap <= 2)) / count[:, None]
    centered = prev - spread(team(prev).mean(2))
    put("prior_cold_rearm", total(centered * (premium & ~survive)) * 0.08)
    # Distinguish same roster continuity from acquiring similar equipment again.
    for lag in (1, 2):
        alive = past(~died, keep & (gap == lag))
        repeated = sum(past(main[:, :, k], keep & (gap == lag)) * main[:, :, k] for k in range(4))
        for key, membership in dict(
            same=repeated * alive,
            old=alive * premium,
            peer=swap(alive) * repeated,
            any=repeated,
            death=repeated * (1 - alive),
            save=repeated * alive * past(bad, keep & (gap == lag)),
            win=repeated * alive * past(won, keep & (gap == lag)),
            wrong=sum(swap(past(main[:, :, k] * ~died, keep & (gap == lag))) * main[:, :, k] for k in range(4)),
            teammate=spread(team(alive).mean(2)) * repeated,
            prior=alive * past(premium, keep & (gap == lag)),
        ).items():
            signed = total(membership)
            put(key + str(lag), -0.025 * signed / np.sqrt(1 + np.abs(signed)))
    return effect


def modify(g, z, d):
    inv = g["idx"]
    now = g["live"]
    r = g["r"]
    retained = g["carry"]
    base = g["freeze"][:, :, 12:16]
    current = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :, 6:10].astype(float)
    # Recent repeated starters. Current activity enters at most at pause.
    live = now & ((current * base[inv]).sum(2) > 0)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:].sum(1) > 0
    moving = z["x"][:, :, :3]
    dist = np.linalg.norm(moving[:, None] - moving[:, :, None], axis=3)
    friend = np.arange(10) // 5
    foe = friend[:, None] != friend
    near = np.where(foe & now[:, None], dist, 1e5).min(2)
    ally = np.where(~foe & now[:, None] & ~np.eye(10, dtype=bool), dist, 1e5).min(2)
    area = z["route"][np.arange(len(r)), z["focus"], -1]
    hp = g["hp"]

    def price(x):
        return -0.025 * x / np.sqrt(1 + abs(x))

    for k, v in dict(
        live=live,
        missing=~live,
        healthy=live & (hp > 80),
        hurt=live & (hp < 100),
        loss=~now,
        near=live & (near < 1000),
        far=live & (near >= 1000),
        alone=live & (ally > 500),
        pair=live & (ally <= 500),
        contact=live & fire,
        quiet=live & ~fire,
        site=live & (area <= 850),
        deep=live & (area > 850),
        long=live & (current[:, :, 0] > 0),
        rifle=live & (current[:, :, 0] == 0),
        full=(g["live"].sum(1) == 10)[:, None],
    ).items():
        d["hold_" + k] = price(total(retained[inv] * v))
    d["duo"] = d["same1"] + d["base"]
    d["duo_team"] = d["teammate1"] + d["team"]
    d["duo_swap"] = d["wrong1"] + d["swapped"]
    d["duo_old"] = d["same2"] + d["time_skip"]
    d["short"] = d["time_recent"] + d["win1"]
    d["plain"] = d["time_recent"] + d["same1"]
    d["upgrade"] = d["same1"] + d["prior_cold_rearm"]
    d["extra"] = d["prior_cold_rearm"] + d["duo"]
    return d


def fit(g, z, d, s):
    """Outer training only. Estimate economy offsets and winner price."""
    first = g["first"]
    inv = g["idx"]
    m = g["rr"]
    y = g["y"][first]
    i, j, keep, gap, past, died, kills, deal, shots, won = g["log"]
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
    current = np.c_[body, trends]
    changes = np.column_stack([d[k][first] for k in ("base", "same1", "eco", "prior_cold_rearm")])
    np.testing.assert_allclose(changes.sum(1), d["combo"][first], atol=1e-10)
    results = {}

    def ridge(x, y, mask, penalty):
        a = x[mask]
        reg = np.eye(a.shape[1]) * penalty
        reg[0, 0] = 0
        return np.linalg.solve(a.T @ a + reg, a.T @ y[mask])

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

        for tag, context in dict(gear=body, prefix=current).items():
            expected = context @ ridge(context, changes, use, 2)
            record("expect_" + tag, expected.sum(1))
            record("clean_" + tag, (changes - expected).sum(1))
            for label, M in dict(main=changes.sum(1)[:, None], roles=changes).items():
                inputs = np.c_[context, 10 * M]
                coef = ridge(inputs, y, use, 4)
                base = context @ ridge(context, y, use, 4)
                record(label + "_" + tag, inputs @ coef - base)
                record("transfer_" + label + "_" + tag, M @ (10 * coef[-M.shape[1] :]).clip(-1, 1))
        for key in (
            *EXTRAS,
            "wrong_combo",
            "old_combo",
            "network",
            "together",
            "extra",
            "same1",
            "eco",
            "base",
            "prior_cold_rearm",
            "repeat_shift",
            "duo",
        ):
            value = d[key][first]
            X = np.c_[current, 10 * value]
            rate = X @ ridge(X, y, use, 4) - current @ ridge(current, y, use, 4)
            record("augmented_" + key, rate)
        # Learn an intercept and a unit price for each term conditional
        # on already holding the current inventory. Check score dependence.
        full = np.c_[current, 10 * changes.sum(1)]
        for tag, select in dict(early=(m <= 12), balanced=(abs(buy) < 0.2)).items():
            q = ridge(full, y, use & select, 4)[-1] * 10
            record("transfer_" + tag, changes.sum(1) * np.clip(q, -1, 1))
    return {k: v[inv] for k, v in results.items()}


def combine(g, z, d):
    i, j, keep, gap, past, died, kills, deal, shots, won = g["log"]
    inv = g["idx"]
    n = len(g["rr"])
    pre = keep & (gap <= 4)
    weak = g["gear0"] < 3000
    premium = g["premium"]

    def swap(v):
        return np.roll(team(v), 1, axis=2).reshape(-1, 10)

    def summed(v, m=pre):
        return 0.08 * total(past(v, m))[inv] / (6 + np.bincount(i, m.astype(float), minlength=n))[inv]

    econ = summed(weak & ~died)
    old = summed(weak & ~died, keep & (gap > 1) & (gap <= 5))
    wrong = summed(swap(weak) & ~died)
    club = summed(weak & ~died, gap <= 4)
    external = summed(weak & ~died, keep & (gap > 4) & (gap <= 8))
    general = summed(spread(team(weak).mean(2)) * ~died)
    high = summed(~weak & ~died)

    def cold(role, m=keep & (gap <= 2)):
        v = past(premium & (deal < 50), m) / (6 + np.bincount(i, m.astype(float), minlength=n))[:, None]
        return 0.08 * total((v - spread(team(v).mean(2))) * role)[inv]

    armed = premium & ~g["survive"]
    np.testing.assert_allclose(cold(armed), d["prior_cold_rearm"])
    d["together"] = econ + d["duo"]
    d.update(
        eco=econ,
        combo=d["extra"] + econ,
        team_all=d["duo_team"] + general,
        wrong_all=d["duo_swap"] + wrong,
        old_all=d["duo_old"] + old,
        club_all=d["same1"] + d["time_half"] + club,
        plus=econ + d["base"],
        stock=econ + d["same1"],
        wrong_eco=d["duo"] + wrong,
        minus=d["duo"] - econ,
        all_high=d["duo"] + high,
        econ_low=d["duo"] + 0.5 * econ,
        quiet=d["duo"] + external,
        pair_shift=d["swapped"] + d["same1"] + econ,
        repeat_shift=d["base"] + d["wrong1"] + econ,
        second=d["duo"] + cold(swap(armed)),
        twin=d["duo"] + cold(armed, keep & (gap >= 2) & (gap <= 3)),
        current=d["duo"] + cold(premium),
        property=d["duo"] + cold(~g["survive"]),
        network=d["duo_team"] + general + cold(swap(armed)),
        wrong_combo=d["duo_swap"] + wrong + cold(swap(armed)),
        old_combo=d["duo_old"] + old + cold(armed, keep & (gap >= 2) & (gap <= 3)),
        smooth=0.5 * (d["together"] + d["extra"]),
        repeat_minus=d["base"] + econ - d["same1"],
    )
    # Keep all other terms fixed when testing the identity of a rearmed
    # player. A reset excludes the preceding half from each history.
    for lag in range(1, 5):
        other = np.roll(team(armed), lag, axis=2).reshape(-1, 10)
        d[f"slot{lag}"] = d["together"] + cold(other)
    d["reverse_actor"] = d["together"] - cold(armed)
    d["lag_actor"] = d["together"] + cold(armed, keep & (gap >= 2) & (gap <= 3))
    d["nonoverlap"] = d["together"] + cold(armed, keep & (gap >= 3) & (gap <= 4))
    d["replaced"] = d["together"] + cold(premium)
    d["killed"] = d["together"] + cold(~g["survive"])
    d["wrong_return"] = d["combo"] - d["same1"] + d["wrong1"]
    d["team_return"] = d["combo"] - d["same1"] + d["teammate1"]
    d["wrong_dead"] = d["combo"] - d["base"] + d["swapped"]
    d["wrong_low"] = d["combo"] - econ + wrong
    d["team_counts"] = d["combo"] - econ + general - d["base"] + d["team"]
    d["without_return"] = d["combo"] - d["same1"]
    d["without_dead"] = d["combo"] - d["base"]
    for threshold in (1, 25, 75, 100):
        m = keep & (gap <= 2)
        v = past(premium & (deal < threshold), m) / (6 + np.bincount(i, m.astype(float), minlength=n))[:, None]
        d[f"below{threshold}"] = d["together"] + 0.08 * total((v - spread(team(v).mean(2))) * armed)[inv]
    # Is the previous casualty overlap sufficient without current equipment?
    # Separate the last two rounds to avoid mistaking simultaneous events
    # (the death and low damage occur together) for multi-round response.
    dead = ~g["survive"]
    isolated = cold(dead)
    d["only_dead"] = isolated
    d["only_actor"] = cold(armed)
    d["only_swap"] = cold(swap(dead))
    d["only_eco"] = isolated + econ
    d["only_stock"] = isolated + d["same1"]
    d["only_base"] = isolated + d["base"]
    d["only_simple"] = isolated + d["base"] + econ
    d["only_last"] = cold(dead, keep & (gap == 1))
    d["only_prior"] = cold(dead, keep & (gap == 2))
    d["previous_death"] = cold(past(died, keep & (gap == 2)) > 0, keep & (gap == 1))
    for key, raw in dict(
        threat=premium,
        poor=(deal < 50),
        fragile=(deal < 50) & (kills == 0),
        initial=(deal < 50) & premium,
        passive=premium & (shots <= 4),
        active=premium & (deal >= 50),
    ).items():
        mask = keep & (gap == 1)
        value = past(raw, mask)
        centered = value - spread(team(value).mean(2))
        d["one_" + key] = 0.08 * total(centered * dead)[inv] / 7
    for key in ["combo", "extra", "together", "smooth", "duo"]:
        q = d[key]
        d[key + "_half"] = 0.5 * q
        d[key + "_high"] = 1.5 * q
        d[key + "_reverse"] = -q
        d[key + "_flip"] = q * np.where(g["lead"] >= 0, 1, -1)
        d[key + "_tail"] = q * (g["rd"] <= 18)
        d[key + "_skip"] = q * (~g["critical"])
    return d


EXTRAS = [
    "only_dead",
    "only_actor",
    "only_swap",
    "only_eco",
    "only_stock",
    "only_base",
    "only_simple",
    "only_last",
    "only_prior",
    "previous_death",
    "one_threat",
    "one_poor",
    "one_fragile",
    "one_initial",
    "one_passive",
    "one_active",
    "slot1",
    "slot2",
    "slot3",
    "slot4",
    "reverse_actor",
    "lag_actor",
    "nonoverlap",
    "replaced",
    "killed",
    "wrong_return",
    "team_return",
    "wrong_dead",
    "wrong_low",
    "team_counts",
    "without_return",
    "without_dead",
    "below1",
    "below25",
    "below75",
    "below100",
]
KEYS = [
    "together",
    "combo",
    "extra",
    "smooth",
    "duo",
    "short",
    "plain",
    "upgrade",
    "teammate1",
    "win1",
    "save1",
    "time_recent",
    "time_pre",
    "time_skip",
    "time_decay",
    "time_five",
    "team_all",
    "wrong_all",
    "old_all",
    "club_all",
    "plus",
    "stock",
    "wrong_eco",
    "minus",
    "all_high",
    "econ_low",
    "quiet",
    "pair_shift",
    "repeat_shift",
    "second",
    "twin",
    "current",
    "property",
    "network",
    "wrong_combo",
    "old_combo",
    "repeat_minus",
    "same1",
    "same2",
    "wrong1",
    "peer1",
    "old1",
    "prior1",
    "death1",
    "any1",
    "base",
    "swapped",
    "team",
    "excess",
    "expensive",
    "kept",
    "any",
    "all",
    "lose",
    "dead_win",
    "low",
    "missed",
    "early",
    "prior_cold_rearm",
    "eco",
    "hold_live",
    "hold_healthy",
    "hold_alone",
    "hold_pair",
    "hold_contact",
    "hold_quiet",
    "hold_long",
    "hold_rifle",
    "combo_half",
    "extra_half",
    "together_half",
    "smooth_half",
    "duo_half",
    "combo_high",
    "extra_high",
    "together_high",
    "smooth_high",
    "duo_high",
    "combo_reverse",
    "extra_reverse",
    "together_reverse",
    "combo_flip",
    "combo_tail",
    "combo_skip",
    "together_tail",
    "together_skip",
]


def project(g, z, d, s, policy):
    ix = z["flags"][s][1].any(0)
    r = g["r"][ix]
    p = load(f"spruceblend-{s}-{policy}", r, "center")[0]
    f = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK

    def tilt(q, v):
        return np.clip(q + 4 * q * (1 - q) * v[ix], f[:, 3], 1 - f[:, 2])

    models = {k: tilt(p, d[k]) for k in KEYS}
    models["center"] = p
    models.update({k: tilt(p, v) for k, v in g["legal"].items()})
    for name, key, label in [
        ("maple", "mapleblend", "both"),
        ("spruce", "spruceblend", "adjusted"),
        ("plain", "rowanblend", "credit"),
        ("pulse", "maplestart", "without"),
        ("juniper", "juniperblend", "soft_center"),
    ]:
        current = load(f"{key}-{s}-{policy}", r, label)[0]
        models["ref_" + name] = current
        for tag in ("together", "combo", "extra"):
            models[name + "_" + tag] = tilt(current, d[tag])
    return models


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


def report(g, s, policy, bank, rows, ix):
    f = g["frame"].iloc[ix].reset_index(drop=True)
    inv = g["idx"][ix]
    y = g["y"][ix]
    rr = g["rd"][ix]
    p = bank["center"]
    clock = g["clock"][ix]
    gear = total(g["gear0"])[inv]
    alive = g["live"][ix].sum(1)
    repeat = g["carry"].sum(1)[inv]
    last = g["saved"].sum(1)[inv]
    tests = dict(
        all=rr > 0,
        opening=g["first"][inv] == np.flatnonzero(ix),
        early=rr <= 12,
        swap=(rr >= 13) & (rr <= 18),
        late=(rr >= 19) & (rr <= 24),
        prefix=rr <= 14,
        tight=abs(gear) <= 5000,
        asym=abs(gear) > 5000,
        close=abs(p - 0.5) < 0.10,
        full=alive == 10,
        loss=alive < 10,
        carry=repeat > 0,
        none=repeat == 0,
        saved=last > 0,
        without=last == 0,
        short=clock <= 25,
        long=clock > 25,
        point=g["critical"][ix],
    )
    if s == "strict" and policy == "clock":
        for name in sorted(f["map"].unique()):
            tests["omit_" + name] = f["map"].to_numpy() != name
    for scope, m in tests.items():
        if scope not in ("all", "opening", "late", "early", "saved", "asym", "tight") and (
            s != "strict" or policy == "review"
        ):
            continue
        core = [
            "combo",
            "together",
            "augmented_only_simple",
            "augmented_only_dead",
            "main_prefix",
            "clean_prefix",
            "wrong_combo",
            "old_combo",
            "augmented_wrong_combo",
            "augmented_old_combo",
        ]
        if scope == "all":
            more = [
                "main_prefix",
                "augmented_network",
                "augmented_together",
                "augmented_extra",
                "augmented_base",
                "augmented_eco",
                "augmented_same1",
                "team_all",
                "network",
                "wrong_all",
                "old_all",
                "stock",
                "plus",
                "same1",
                "eco",
                "base",
                "prior_cold_rearm",
                "combo_half",
                "combo_high",
                "combo_skip",
                "transfer_early",
                "transfer_balanced",
                "expect_prefix",
            ]
            core = list(KEYS) + list(g["legal"]) if s == "strict" else core + more
        checks = [("center", k) for k in core]
        if scope in ("all", "opening", "late", "early"):
            checks.extend(
                [
                    ("augmented_only_swap", "augmented_only_dead"),
                    ("augmented_only_dead", "augmented_only_actor"),
                    ("augmented_previous_death", "augmented_only_prior"),
                    ("main_prefix", "augmented_only_simple"),
                ]
            )
            checks.extend(
                (k, "main_prefix")
                for k in (
                    "combo",
                    "augmented_wrong_combo",
                    "augmented_old_combo",
                    "augmented_network",
                    "augmented_together",
                    "augmented_extra",
                    "clean_prefix",
                )
            )
            checks.extend(
                (k, "combo") for k in ("wrong_combo", "old_combo", "network", "together", "extra", "expect_prefix")
            )
        if scope == "all":
            checks.extend(("augmented_" + k, "main_prefix") for k in EXTRAS)
            checks.extend(("center", "augmented_" + k) for k in EXTRAS[:16])
            checks.extend(
                (k, "together")
                for k in (
                    "team_all",
                    "wrong_all",
                    "old_all",
                    "wrong_eco",
                    "repeat_shift",
                    "pair_shift",
                    "duo",
                    "stock",
                    "plus",
                )
            )
            checks.extend((k, "extra") for k in ("second", "twin", "duo"))
            checks.extend(("ref_" + base, base + "_combo") for base in ("plain", "pulse", "juniper", "maple", "spruce"))
        checks = list(dict.fromkeys(checks))
        frame = f.iloc[m]
        w = weights(frame) if policy == "review" else np.ones(len(frame))
        keys = {k for pair in checks for k in pair}
        evaluate(rows, s, policy, scope, frame, y[m], {k: bank[k][m] for k in keys}, checks, w)


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    g = roster_history(z)
    d = combine(g, z, modify(g, z, price_history(g, z)))
    verify(g, d)
    rows = []
    for s in ("strict", "maps", "teams", "extra"):
        g["legal"] = fit(g, z, d, s)
        for policy in ("clock", "review"):
            bank = project(g, z, d, s, policy)
            ix = z["flags"][s][1].any(0)
            r = g["r"][ix]
            assert all(v.shape == r.shape and np.all((v >= 0) & (v <= 1)) for v in bank.values())
            tmp = OUT / f"beechstart-{s}-{policy}-part-local.npz"
            np.savez(tmp, r=r, **bank)
            tmp.replace(OUT / f"beechstart-{s}-{policy}-local.npz")

            report(g, s, policy, bank, rows, ix)
    pd.DataFrame(rows).to_csv(OUT / "beechstart.csv", float_format="%.9f", index=False)


if __name__ == "__main__":
    main()
