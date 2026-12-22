"""Petedunnite. Do teammates' early shots predict a wounded trader's survival?

Development only. Index the first positive opposing gun damage within
64 ticks after an Esseneite kill. Assign each wound to the most recent
eligible kill. A trade requires the defeated opponent to have gun-killed
a teammate of the focal player in the previous 96 ticks. For a wider
training population include the first wound after 32 ticks without such
an injury. One case per round, player and wound tick. Retain simultaneous
injuries from several rivals and flag ambiguous source labels in review.

Read 16 ticks after injury, with an 8-tick sensitivity reading. Require
the focal player, a teammate, at least one rival and round still active.
Count early exits separately. These landmark forecasts omit the fastest
rescues and deaths. Measure the shooter's survival and their team's gun
damage to the source by 64 ticks after the wound, allowing early round
ends. Support requires teammate gun damage strictly after the reading.
For multiple same-tick sources use the first in replay order. Payback is
a teammate gun kill of that source after reading, within the same window.
The source of damage and their fate are retrospective labels only.
Linked_refit uses only post-kill wounds for training and scoring. Its
counter clock ends 96 ticks after the original kill to match Esseneite.
Count opposing firearm deaths after the reading. Alive96 includes all
causes of death. A shot and a gun injury are distinct events.

Contrast rows compare groups with and without a surviving teammate
firing since the wound. Base residuals subtract held-out action risk
from observed outcomes. These are descriptive risk differences.
Main comparison adds friendly firing in ticks 1 through the reading to
health, public numbers, trade status, own fire and injury updates, and
preceding teammate activity. New fire marks a living teammate firing
after wound with no shot in the prior 32 ticks through injury. Test
a displaced timing window and a separate model adding public teammate
kills. A gunshot does not establish contact, intent or communication.
Use Esseneite estimated HP, never opponent positions or hidden identities.
No causal interpretation of comparisons or replay advice.

Ridge logistic with training scales. Strict excludes both teams, event
and map. Teams permits map. Maps excludes map alone. Positive Brier gain
is reference minus new loss. Intervals use 5,000 paired series resamples
holding predictions fixed. Alerts retain the earliest qualifying case per
round, highest score on ties. Lead is seconds to first teammate hit on
true positives. Replay examples give absolute reading tick, one-based
friendly slot and offsets at 64 Hz. Exploratory.
"""

import numpy as np
import pandas as pd
from esseneiteview16 import OUT, bootstrap, cases, first, folds, load, logits, scale, snapshot, window
from scipy.special import expit

FILE = OUT / "petedunniteview.csv"


def index(z):
    r, tt, s, v, g, k, p = z["raw"].T
    mask = (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (g == 1) & (k == 0) & (p > 0)
    r, tick, source, i = z["raw"][mask, :4].T
    key = (r * 10 + i) * 10**7 + tick
    original = source
    key, ix, mapping = np.unique(key, return_index=True, return_inverse=True)
    r, tick, source, i = [x[ix] for x in (r, tick, source, i)]
    multi = np.zeros(len(ix), bool)
    np.logical_or.at(multi, mapping, original != source[mapping])
    previous = np.r_[99999999, np.diff(key)]
    kill = cases(z, 0)
    stamp = (kill["r"] * 10 + kill["i"]) * 10**7 + kill["tick"]
    order = stamp.argsort()
    j = order[np.searchsorted(stamp[order], key) - 1]
    delta = key - stamp[j]
    linked = (delta > 0) & (delta <= 64) & (delta <= previous)
    trade = linked & kill["trade"][j]
    use = linked | (previous > 32)
    lag = np.where(linked, delta, 0)
    return {
        name: value[use]
        for name, value in dict(
            r=r, tick=tick, i=i, source=source, multi=multi, linked=linked, trade=trade, lag=lag
        ).items()
    }


def assemble(d, z, q, delay, rows):
    r, tick, i, source = [q[k] for k in ("r", "tick", "i", "source")]
    now = tick + delay
    w = np.arange(len(i))
    live = z["fall"][r] > now[:, None]
    team = np.arange(10)[None, :] // 5 == i[:, None] // 5
    mates = live & team & (np.arange(10)[None, :] != i[:, None])
    enemy = (live & ~team).sum(1)
    alive = live[w, i]
    keep = alive & mates.any(1) & (enemy > 0) & (z["end"][r] > now)
    nonfatal = z["fall"][r, i] > tick
    for name, m in dict(all=r >= 0, linked=q["linked"], trade=q["trade"]).items():
        rows.append(
            dict(
                kind="selection",
                delay=delay,
                scope=name,
                n=m.sum(),
                nonfatal=(m & nonfatal).sum(),
                died_early=(m & nonfatal & ~alive).sum(),
                no_mate=(m & alive & ~mates.any(1)).sum(),
                accepted=(m & keep).sum(),
            )
        )
    t = {k: v[keep] for k, v in q.items()}
    r, tick, i, source, now, mates, enemy = [a[keep] for a in (r, tick, i, source, now, mates, enemy)]
    n = len(r)
    w = np.arange(n)
    hp, known, ix, gap = snapshot(z, r, now)
    act = z["state"][ix, i, 1:] * known[:, None]
    own = mates.sum(1) + 1
    health = hp[w, i]
    planted = now >= z["plant"][r]
    a, e = window(z["raw"], r, tick - 64, 128)
    _, moment, s, v, gun, kind, points = e.T
    age = moment - tick[a]
    valid = (s >= 0) & (gun == 1)
    ally = valid & (s // 5 == i[a] // 5) & (s != i[a])
    opp = valid & (v >= 0) & (s // 5 != v // 5)
    hurt = opp & (kind == 0) & (points > 0)
    kill = opp & (kind == 1)
    gunfire = valid & (kind == 2)
    before = (age <= 0) & (age > -32)
    short = (age <= 0) & (age > -delay)
    post = (age > 0) & (age <= delay)
    future = age > delay

    def tally(flag):
        return np.bincount(a[flag], minlength=n)

    def mask(flag):
        return tally(flag) > 0

    def players(flag):
        result = np.zeros((n, 10), bool)
        result[a[flag], s[flag]] = True
        return result & mates

    def first_time(flag):
        out = np.full(n, 999)
        np.minimum.at(out, a[flag], age[flag] - delay)
        return out

    my_shot = gunfire & (s == i[a])
    fired = gunfire & ally
    prior = players(fired & before)
    updated = players(fired & post)
    stale = players(fired & (age <= -32) & (age > -32 - delay))
    replies = updated & ~prior
    continued = updated & prior
    kills = mask(kill & ally & post)
    immediate = mask(hurt & ally & post & (v == source[a]))
    early_pay = mask(kill & ally & post & (v == source[a]))
    hit = first_time(hurt & ally & future & (v == source[a]))
    pay = first_time(kill & ally & future & (v == source[a]))
    loss = z["fall"][r, i] - now
    safe = loss > 64 - delay
    assert (loss > 0).all()
    y = dict(
        survive=safe,
        support=hit < 999,
        payback=pay < 999,
        own=mask(kill & future & (s == i[a])),
        win=d.win.to_numpy()[r] != i // 5,
    )
    base = np.c_[
        i // 5,
        own,
        enemy,
        own - enemy,
        planted,
        (now - z["start"][r]) / 64,
        health,
        health <= 30,
        (mates * hp).sum(1),
        known,
        gap.clip(max=320),
        act,
        t["linked"],
        t["trade"],
        t["lag"],
        tally(hurt & before & (v == i[a])),
        tally(hurt & post & (v == i[a])),
        tally(my_shot & before),
        tally(my_shot & post),
        prior.sum(1),
        tally(fired & before),
        tally(hurt & before & mates[a, v]),
        tally(hurt & post & mates[a, v]),
    ]

    def add(matrix, on):
        return np.c_[matrix, on.any(1), on.sum(1)]

    control = np.c_[base, kills]
    x = dict(
        base=base,
        fire=add(base, updated),
        lag=add(base, stale),
        recent=add(base, players(fired & short)),
        reply=np.c_[base, replies.any(1), continued.any(1)],
        control=control,
        both=add(control, updated),
    )
    pre = prior.any(1)
    post = updated.any(1)
    new = replies.any(1)
    linked = t["linked"]
    trade = t["trade"]
    masks = dict(
        all=i >= 0,
        linked=linked,
        trade=trade,
        fresh=~linked,
        low=health <= 40,
        once=np.isin(w, np.unique(r, return_index=True)[1]),
        ct=i >= 5,
        t=i < 5,
        before=pre,
        after=post,
        new=new,
        continued=continued.any(1),
        stopped=pre & ~post,
        quiet=~pre,
        silent=~pre & ~post,
        opened=~pre & post,
        none=~post,
        ally_kill=kills,
        no_kill=~kills,
        no_overlap=~t["multi"],
    )
    for key in ("after", "new", "quiet", "opened", "silent", "none", "ally_kill", "no_kill", "continued"):
        masks["trade_" + key] = trade & masks[key]
        masks["linked_" + key] = linked & masks[key]
    t.update(
        now=now,
        health=health,
        post=post,
        new=new,
        immediate=immediate,
        early_pay=early_pay,
        hit=hit,
        pay=pay,
        loss=loss,
        prior=pre,
        kills=kills,
    )
    print(
        "cases", delay, n, "linked", linked.sum(), "trade", trade.sum(), "trade fire", (trade & post).sum(), flush=True
    )
    return t, y, x, masks


def fit(x, truth, group, cv):
    p = {k: np.full_like(truth, np.nan) for k in x}
    for a, b in cv:
        train, test = a[group], b[group]
        assert not (train & test).any() and np.isnan(p["base"][test]).all()
        for name, v in x.items():
            left, right = scale(v, train, test)
            p[name][test] = expit(right @ logits(left, truth[train], steps=14))
    assert all(np.isfinite(q).all() for q in p.values())
    return p


def calls(rows, d, t, y, masks, p, delay):
    for name in ("all", "linked", "trade"):
        for model in ("base", "fire"):
            q = p[model][:, 1]
            for cut in (0.1, 0.2, 0.3, 0.4):
                idx = first(t["r"], t["now"], q, masks[name] & (q >= cut))
                if not len(idx):
                    continue
                hit = idx[y["support"][idx]]
                rows.append(
                    dict(
                        kind="call",
                        scope=name,
                        delay=delay,
                        model=model,
                        split="strict",
                        target="support",
                        n=len(idx),
                        rounds=len(np.unique(t["r"][masks[name]])),
                        hits=len(hit),
                        miss=len(idx) - len(hit),
                        observed=len(hit) / len(idx),
                        pred=q[idx].mean(),
                        cut=cut,
                        lead=np.median(t["hit"][hit]) / 64 if len(hit) else np.nan,
                        survive=y["survive"][idx].sum(),
                        win=y["win"][idx].sum(),
                    )
                )
                if name != "trade" or model != "fire" or cut != 0.1:
                    continue
                for label, condition in dict(hit=y["support"], miss=~y["support"]).items():
                    pool = idx[condition[idx] & t["post"][idx]]
                    if not len(pool):
                        continue
                    j = pool[np.argmax(q[pool])]
                    ex = d.iloc[t["r"][j]]
                    print(
                        "replay",
                        delay,
                        label,
                        ex.pair,
                        ex["map"],
                        ex["round"],
                        int(t["now"][j]),
                        "CT" if t["i"][j] >= 5 else "T",
                        int(t["i"][j] % 5 + 1),
                        {k: round(float(v[j, 1]), 4) for k, v in p.items()},
                        {k: int(t[k][j]) for k in ("health", "lag", "prior", "post", "new", "hit", "pay", "early_pay")},
                        "loss",
                        int(t["loss"][j]) if not y["survive"][j] else None,
                        "win",
                        int(y["win"][j]),
                        flush=True,
                    )


def rates(rows, d, t, y, masks, p, delay):
    for scope in ("all", "linked", "trade", "quiet", "linked_quiet", "no_kill", "linked_no_kill"):
        m = masks[scope]
        r = t["r"][m]
        g, n = pd.factorize(d.series.iloc[r])
        count = len(n)
        boot = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
        group = t["post"][m]

        def averages(weights, val, boot=boot, g=g):
            mass = np.bincount(g, weights)
            total = np.bincount(g, weights * val)
            denom = boot @ mass
            return total.sum() / mass.sum(), (boot @ total) / np.where(denom > 0, denom, np.nan)

        for col, key in enumerate(y):
            if key == "own":
                continue
            for ref in ("raw", "base"):
                z = y[key][m].astype(float)
                if ref == "base":
                    z -= p["base"][m, col]
                a, pa = averages(group, z)
                b, pb = averages(~group, z)
                lo, hi = np.nanquantile(pa - pb, [0.025, 0.975])
                rows.append(
                    dict(
                        kind="contrast",
                        scope=scope,
                        delay=delay,
                        model="fire",
                        split="strict",
                        target=key,
                        ref=ref,
                        n=len(r),
                        shots=group.sum(),
                        rounds=len(np.unique(r)),
                        observed=a,
                        base=b,
                        gain=a - b,
                        low=lo,
                        high=hi,
                        series=count,
                    )
                )


def evaluate(rows, d, t, y, truth, masks, p, delay, split):
    err = {k: (v - truth) ** 2 for k, v in p.items()}
    if split == "strict":
        calls(rows, d, t, y, masks, p, delay)
        rates(rows, d, t, y, masks, p, delay)
    print("results", delay, split, {k: round(float(v[:, 1].mean()), 5) for k, v in err.items()}, flush=True)
    contrasts = (
        ("fire", "base"),
        ("fire", "lag"),
        ("fire", "recent"),
        ("reply", "fire"),
        ("both", "control"),
        ("control", "base"),
    )
    for name, m in masks.items():
        if not m.any():
            continue
        r = t["r"][m]
        meta = dict(scope=name, delay=delay, n=len(r), rounds=len(np.unique(r)), split=split)
        if split == "strict":
            hit = m & y["support"]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: v[m].sum() for k, v in y.items()},
                    hp=t["health"][m].mean(),
                    immediate=t["immediate"][m].sum(),
                    early_pay=t["early_pay"][m].sum(),
                    multi=t["multi"][m].sum(),
                    shots=t["post"][m].sum(),
                    new=t["new"][m].sum(),
                    lead=np.median(t["hit"][hit]) / 64 if hit.any() else np.nan,
                )
            )
        if name not in (
            "all",
            "linked",
            "trade",
            "fresh",
            "once",
            "t",
            "ct",
            "low",
            "quiet",
            "no_kill",
            "no_overlap",
            "linked_quiet",
            "linked_no_kill",
        ):
            continue
        if split != "strict" and name not in ("all", "linked", "trade"):
            continue
        ci = bootstrap(d, r)
        for model, ref in contrasts:
            if model not in p or ref not in p:
                continue
            if name not in ("all", "linked", "trade") and model != "both" and (model, ref) != ("fire", "base"):
                continue
            for j, key in enumerate(y):
                if name not in ("all", "linked", "trade") and key not in ("survive", "support", "win"):
                    continue
                loss = err[model][m, j]
                base = err[ref][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        observed=truth[m, j].mean(),
                        pred=p[model][m, j].mean(),
                        **ci(base - loss),
                    )
                )


def linked_refit(rows, d, z, t, x, masks, delay):
    """Align the counter clock to the original kill and fit only linked cases."""
    use = masks["linked"]
    r = t["r"][use]
    i = t["i"][use]
    stamp = t["tick"][use] - t["lag"][use]
    assert (t["now"][use] < stamp + 96).all()
    fall = z["fall"][r, i]
    died = fall <= stamp + 96
    counter = died & (z["by"][r, i] >= 0)
    y = dict(counter=counter, alive96=~died, win=d.win.to_numpy()[r] != i // 5)
    truth = np.column_stack(list(y.values())).astype(float)
    group, plan = folds(d, r)
    for split, cv in plan.items():
        designs = {k: v[use] for k, v in x.items() if k in ("base", "fire", "control", "both", "recent")}
        p = fit(designs, truth, group, cv)
        for name in ("linked", "trade", "linked_no_kill"):
            m = masks[name][use]
            meta = dict(scope=name, delay=delay, n=m.sum(), rounds=len(np.unique(r[m])), split=split)
            ci = bootstrap(d, r[m])
            if split == "strict":
                post = t["post"][use]
                for label, condition in (("fired", post), ("none", ~post)):
                    sub = m & condition
                    rows.append(
                        dict(
                            kind="counter_group",
                            delay=delay,
                            scope=name,
                            split=split,
                            model=label,
                            n=sub.sum(),
                            rounds=len(np.unique(r[sub])),
                            counter=counter[sub].sum(),
                            alive96=(~died[sub]).sum(),
                            win=y["win"][sub].sum(),
                            lead=np.median((fall - t["now"][use])[sub & counter]) / 64
                            if (sub & counter).any()
                            else np.nan,
                        )
                    )
            for model, ref in (("fire", "base"), ("fire", "recent"), ("both", "control")):
                for col, key in enumerate(y):
                    loss = (p[model][m, col] - truth[m, col]) ** 2
                    base = (p[ref][m, col] - truth[m, col]) ** 2
                    rows.append(
                        dict(
                            kind="linked_refit",
                            **meta,
                            target=key,
                            model=model,
                            ref=ref,
                            score=loss.mean(),
                            base=base.mean(),
                            observed=truth[m, col].mean(),
                            pred=p[model][m, col].mean(),
                            **ci(base - loss),
                        )
                    )


def main():
    d, z = load()
    q = index(z)
    rows = []
    for delay in (16, 8):
        t, y, x, masks = assemble(d, z, q, delay, rows)
        linked_refit(rows, d, z, t, x, masks, delay)
        truth = np.column_stack(list(y.values())).astype(float)
        group, plan = folds(d, t["r"])
        for split, cv in plan.items():
            designs = {k: v for k, v in x.items() if split == "strict" or k in ("base", "fire", "control", "both")}
            p = fit(designs, truth, group, cv)
            evaluate(rows, d, t, y, truth, masks, p, delay, split)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
