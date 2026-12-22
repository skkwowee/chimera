"""Schefferite. Can teammate help reach the attacker before a casualty?

Development only. Open at every eligible fresh nonfatal preplant wound
in Refugegrid with a surviving ally, a rival and round remaining. No
teammate shot, contact or later survival is required to enter. The main
test starts at injury, before choosing a helper by any later behavior.
Repeat at +16 ticks among still eligible cases. Retain previously hit
or eliminated attackers and allow later planting. Clean is a diagnostic
scoring subset with source still alive and no prior teammate gun damage
to that source strictly after the wound. Never use survivor status of
that particular rival or an enemy identity as a model input.

Find the first positive opposing firearm injury to the original attacker
by any of the wounded player's teammates after the reading by tick +64.
Early requires the first such hit strictly before the injured player's
death. Late requires it strictly after. Ties contribute only to any hit.
Joint is a hit and survival of the wounded player to +64 or round end.
Trade is a teammate gun kill of the source strictly after that source
gun-kills the wounded player, both within +64. These are temporal labels,
not evidence of saving someone or of communication, intent or perception.

Base uses friendly status, movement, firing, numbers and time. Sight uses
anonymous estimated screens and centering. Project adds agreement between
a living teammate's current gaze and hypothetical points along the wounded
player's coarse estimated screen bearing at injury. See Johannsenite and
Kosmochlor for visibility and projection approximations. Compare alternate
gaze timings and randomly displaced friendly headings. The spectator-only
grouping uses actual rival matching for diagnosis. Named helper rules use
only the friendly information available at each clock. No hidden opponent
attributes are supplied to those rules.

Primary comparison is Project vs Sight for early hit at injury. Fit
independent ridge logistics and compare to splitting the problem into
any hit and conditional first-hit ordering, each fit on training only.
Race multiplies any-hit probability by the probability of each order
estimated in non-tied training hits, with a training tie rate.
Joint further multiplies by survival probability given an early hit.
No_lane omits projection in both conditional fits. Fixed substitutes training
fractions. Order scores condition on future non-tie hits for diagnosis.
For joint survival compare with the product of marginal probabilities.
Strict excludes both teams, tournament and map. Teams permits map. Maps
excludes map alone. Positive gain is reference minus new Brier. Intervals
use 5,000 paired series resamples holding forecasts fixed. Alerts use one
earliest reading per round, highest probability on ties. Lead uses seconds
to first hit. Replay examples use absolute reading tick and one-based
friendly slots. Exploratory secondary tests with overlapping windows.
"""

import numpy as np
import pandas as pd
from johannseniteview16 import (
    OUT,
    assemble,
    bootstrap,
    camera,
    first,
    folds,
    link,
    load,
    logits,
    norm,
    read,
    reports,
    scale,
    sight,
    window,
    wrap,
)
from kosmochlorview16 import direction
from omphaciteview16 import bank_read
from scipy.special import expit

FILE = OUT / "schefferiteview.csv"


def initial(b):
    data = bank_read()
    ids = np.flatnonzero(data["age"] == 0)
    key = data["r"][ids] * 10**7 + data["tick"][ids]
    assert (np.diff(key) > 0).all()
    return key, data["seen"][ids, 0]


def sample(d, b, t, z, delay, cache):
    r, tick, now, ix = [t[k] for k in ("r", "tick", "now", "ix")]
    slots = np.searchsorted(b["off"], [-16, 0, delay])
    np.testing.assert_array_equal(b["off"][slots], [-16, 0, delay])
    past, old, cur = [b["x"][ix, a] for a in slots]
    key = tick + r * 10**7
    row = np.searchsorted(cache[0], key)
    np.testing.assert_array_equal(cache[0][row], key)
    initial_view = camera(old, cache[1][row])
    live = cur[:, :, 5] > 0
    np.testing.assert_array_equal(live, z["fall"][r] > now[:, None])
    if delay:
        meta = d.iloc[r].reset_index(drop=True)
        meta["seconds"] = (now - z["start"][r]) / 64
        seen = camera(cur, sight(dict(cur=cur, live=live, frame=meta)))
    else:
        seen = initial_view
    return past, old, cur, initial_view, seen


def events(z, t, y, delay):
    r, i, src, now, tick = [t[k] for k in ("r", "i", "source", "now", "tick")]
    n = len(r)
    a, e = window(z["raw"], r, tick - 64, 128)
    _, at, s, v, gun, kind, points = e.T
    dt = at - now[a]
    ally = (s >= 0) & (s != i[a]) & (s // 5 == i[a] // 5) & (gun == 1)
    shot = ally & (kind == 2) & (dt <= 0) & (dt > -32)
    injury = ally & (kind == 0) & (v == src[a]) & (points > 0) & (dt > 0)
    lethal = ally & (kind == 1) & (v == src[a]) & (dt > 0)
    fire = np.full((n, 10), 99)
    hits = np.full((n, 10), 999)
    np.minimum.at(fire, (a[shot], s[shot]), -dt[shot])
    np.minimum.at(hits, (a[injury], s[injury]), dt[injury])
    h = hits.min(1)
    pay = np.full(n, 999)
    np.minimum.at(pay, a[lethal], dt[lethal])
    loss = z["fall"][r, i] - now
    hit = h < 999
    survive = loss > 64 - delay
    np.testing.assert_array_equal(y["support"], hit)
    np.testing.assert_array_equal(y["survive"], survive)
    early = hit & (h < loss)
    late = hit & (h > loss)
    tie = hit & (h == loss)
    trade = (pay < 999) & (pay > loss) & (z["by"][r, i] == src)
    joint = hit & survive
    t.update(h=h, loss=loss, actor_hit=hits, fire=fire, tie=tie, pay=pay, source_live=z["fall"][r, src] > now)
    assert np.array_equal(hit, early | late | tie) and not (joint & ~early).any()
    return dict(early=early, late=late, hit=hit, joint=joint, trade=trade, survive=survive, win=y["win"])


def geometry(t, past, old, cur, prior, view, delay):
    i, r, w = t["i"], t["r"], np.arange(len(cur))
    mates = (
        (cur[:, :, 5] > 0) & (np.arange(10)[None, :] // 5 == i[:, None] // 5) & (np.arange(10)[None, :] != i[:, None])
    )
    assert mates.any(1).all()
    eye = cur[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * cur[:, :, 11]
    chest = cur[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * cur[:, :, 11]
    heading = direction(cur[:, :, 3], -cur[:, :, 4])

    def cosine(q):
        delta = q[:, None] - eye[:, :, None]
        return (delta * heading[:, :, None]).sum(-1) / norm(delta).clip(min=1)

    screen = view & mates[:, :, None]
    score = np.maximum(cosine(chest), cosine(eye))
    err = np.rad2deg(np.arccos(np.where(screen, score, -1).clip(-1, 1)))
    tight = err.min(2)
    correct = err[w[:, None], np.arange(10)[None, :], t["source"][:, None]]
    saw = screen.any(2)
    center = tight <= 5
    anchor, a, b = reports(old, prior, np.arange(10)[None, :] == i[:, None])
    bearing = direction(a, b)[w, i]
    ranges = np.array([128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
    points = anchor[w, i, None] + bearing[:, None] * ranges[None, :, None]
    diff = points[:, None] - eye[:, :, None]
    dist = norm(diff)
    active = prior[w, i].any(1)
    feasible = mates[:, :, None] & (dist >= 64) & (dist <= 3072) & active[:, None, None]

    def error(gaze):
        cos = (diff * gaze[:, :, None]).sum(-1) / dist.clip(min=1)
        return np.rad2deg(np.arccos(np.where(feasible, cos, -1).max(2).clip(-1, 1)))

    angle = error(heading)
    earlier = old if delay else past
    stale = error(direction(earlier[:, :, 3], -earlier[:, :, 4]))
    wrong = error(direction(cur[:, :, 3] + np.random.default_rng(16).choice([-45, 45], mates.shape), -cur[:, :, 4]))
    near = norm(eye - eye[w, i, None])
    firing = (t["fire"] < 32) & mates
    speed = norm(cur[:, :, :2] - earlier[:, :, :2]) * 4
    turn = abs(wrap(cur[:, :, 3] - earlier[:, :, 3])).clip(max=90)

    def total(v):
        return (mates * v).sum(1)

    extra = np.c_[
        cur[w, i, 5:10],
        speed[w, i],
        turn[w, i],
        total(cur[:, :, 7]),
        total(cur[:, :, 9] > 0),
        total(speed) / mates.sum(1),
        total(turn) / mates.sum(1),
        total(cur[:, :, 14] > 0),
        np.where(mates, near, np.inf).min(1).clip(max=2000),
        firing.sum(1),
    ]
    action = np.c_[t["base"], extra]
    contact = np.c_[action, active, view[w, i].any(1), saw.sum(1), (saw & firing).any(1)]
    sight_x = np.c_[contact, center.sum(1), (center & firing).any(1), np.maximum(0, 1 - tight.min(1) / 20)]

    def extend(err):
        match = err <= 8
        return np.c_[
            sight_x,
            match.sum(1),
            (match & firing).any(1),
            (match & center).any(1),
            (match & center & firing).any(1),
            np.maximum(0, 1 - err.min(1) / 20),
        ]

    designs = dict(
        base=action,
        own=np.c_[action, active, view[w, i].any(1)],
        contact=contact,
        sight=sight_x,
        project=extend(angle),
        stale=extend(stale),
        rotate=extend(wrong),
    )

    def rank(cost):
        return np.where(mates, cost, np.inf).argmin(1)

    # Fixed rule. Rank a centered and aligned helper first, then any
    # centered helper, then a visible rival, matched gaze and recent fire.
    def quality(err):
        return -8.0 * center - 4.0 * saw - 2.0 * (err <= 8) - 1.0 * firing + near.clip(max=5000) / 10000

    picks = dict(
        near=rank(near),
        fire=rank(t["fire"] + near.clip(max=5000) / 10000),
        sight=rank(quality(np.full_like(angle, 180))),
        project=rank(quality(angle)),
        stale=rank(quality(stale)),
        rotate=rank(quality(wrong)),
    )
    j = picks["project"]
    align = center & (angle <= 8)
    order = np.lexsort((i, t["now"], r))
    first_rows = order[np.unique(r[order], return_index=True)[1]]
    masks = dict(
        all=r >= 0,
        first=np.isin(w, first_rows),
        quiet=~firing.any(1),
        fired=firing.any(1),
        align=align.any(1),
        no_align=~align.any(1),
        center=center.any(1),
        report=active,
        disagree=active & center.any(1) & ~align.any(1),
        no_report=~active,
        solo=mates.sum(1) == 1,
        choice=mates.sum(1) >= 2,
        contested=center.sum(1) >= 2,
        exact=(correct <= 5).any(1),
        elsewhere=center.any(1) & ~(correct <= 5).any(1),
        clean=t["source_live"] & ~t["immediate"],
        afterkill=t["linked"],
        t=i < 5,
        ct=i >= 5,
    )
    for key in ("align", "disagree", "exact", "elsewhere"):
        masks["clean_" + key] = masks["clean"] & masks[key]
        masks["quiet_" + key] = masks["quiet"] & masks[key]
    t.update(
        picks=picks,
        exact=masks["exact"],
        aligned=masks["align"],
        selected=j,
        selected_correct=correct[w, j] <= 5,
        selected_hit=t["actor_hit"][w, j],
    )
    return designs, masks


def fit(x, truth, group, cv):
    p = {k: np.full_like(truth, np.nan) for k in x}
    cond = np.full((len(truth), 3), np.nan)
    fixed = cond.copy()
    no_lane = cond.copy()
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p["project"][te]).all()
        for name, value in x.items():
            left, right = scale(value, tr, te)
            p[name][te] = expit(right @ logits(left, truth[tr], steps=14))
        among = tr & (truth[:, 2] > 0)
        distinct = tr & (truth[:, 0] + truth[:, 1] > 0)
        early = tr & (truth[:, 0] > 0)
        mass = distinct.sum() / among.sum()
        fixed[te] = truth[among][:, [0, 1, 3]].mean(0)
        for model, result in (("project", cond), ("sight", no_lane)):
            left, right = scale(x[model], distinct, te)
            before = expit(right @ logits(left, truth[distinct, :1], steps=14)).ravel()
            left, right = scale(x[model], early, te)
            survive = expit(right @ logits(left, truth[early, 3:4], steps=14)).ravel()
            result[te] = mass * np.c_[before, 1 - before, before * survive]
    direct = p["project"]
    for name, probs in (("race", cond), ("fixed", fixed), ("no_lane", no_lane)):
        q = direct.copy()
        q[:, [0, 1, 3]] = direct[:, 2:3] * probs
        assert (q[:, 3] <= q[:, 0] + 1e-10).all() and (q[:, 0] + q[:, 1] <= q[:, 2] + 1e-10).all()
        p[name] = q
    p["independent"] = direct.copy()
    p["independent"][:, 3] = direct[:, 2] * direct[:, 5]
    assert all(np.isfinite(v).all() for v in p.values())
    return p


def choices(rows, d, t, masks, delay):
    w = np.arange(len(t["h"]))
    hit = {key: t["actor_hit"][w, j] for key, j in t["picks"].items()}
    first_hit = {key: (v == t["h"]) & (v < 999) for key, v in hit.items()}
    good = {key: v & (t["h"] < t["loss"]) for key, v in first_hit.items()}
    for scope in ("all", "choice", "contested", "align", "quiet", "clean", "first"):
        m = masks[scope]
        if not m.any():
            continue
        ci = bootstrap(d, t["r"][m])
        correct = good["project"][m].astype(float)
        for name in ("near", "fire", "sight", "stale", "rotate"):
            base = good[name][m].astype(float)
            rows.append(
                dict(
                    kind="helper",
                    scope=scope,
                    delay=delay,
                    model="project",
                    ref=name,
                    target="early",
                    n=m.sum(),
                    hits=correct.sum(),
                    firsts=first_hit["project"][m].sum(),
                    observed=correct.mean(),
                    switched=(t["picks"][name][m] != t["selected"][m]).sum(),
                    base=base.mean(),
                    **ci(correct - base),
                )
            )


def calls(rows, d, t, y, p, delay):
    r = t["r"]
    for name in ("base", "sight", "project", "race"):
        q = p[name][:, 0]
        for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
            idx = first(r, t["now"], q, q >= cut)
            if not len(idx):
                continue
            hit = idx[y["early"][idx]]
            rows.append(
                dict(
                    kind="call",
                    scope="all",
                    delay=delay,
                    model=name,
                    target="early",
                    cut=cut,
                    n=len(idx),
                    rounds=len(np.unique(r)),
                    hits=len(hit),
                    miss=len(idx) - len(hit),
                    observed=len(hit) / len(idx),
                    pred=q[idx].mean(),
                    lead=np.median(t["h"][hit]) / 64 if len(hit) else np.nan,
                    late=y["late"][idx].sum(),
                    joint=y["joint"][idx].sum(),
                    win=y["win"][idx].sum(),
                )
            )
            if delay or cut != 0.2 or name != "project":
                continue
            for label, select in dict(hit=y["joint"], late=y["late"], miss=~y["hit"]).items():
                sub = idx[select[idx] & t["aligned"][idx]]
                if not len(sub):
                    continue
                j = sub[np.argmax(q[sub])]
                ex = d.iloc[r[j]]
                print(
                    "replay",
                    label,
                    ex.pair,
                    ex["map"],
                    ex["round"],
                    int(t["now"][j]),
                    "CT" if t["i"][j] >= 5 else "T",
                    "wounded",
                    t["i"][j] % 5 + 1,
                    "helper",
                    t["selected"][j] % 5 + 1,
                    {k: round(float(p[k][j, 0]), 4) for k in ("base", "sight", "project", "race")},
                    {k: int(t[k][j]) for k in ("h", "pay", "selected_hit", "selected_correct")},
                    "loss",
                    int(t["loss"][j]) if not y["survive"][j] else None,
                    "win",
                    int(y["win"][j]),
                    flush=True,
                )


def timing(rows, d, t, y, masks, p, delay, split):
    """Future hits define a retrospective scoring subset only."""
    for scope in ("all", "quiet", "first"):
        if scope != "all" and split != "strict":
            continue
        m = masks[scope] & y["hit"] & ~t["tie"]
        ci = bootstrap(d, t["r"][m])
        for model, ref in (("race", "fixed"), ("race", "no_lane"), ("no_lane", "fixed")):

            def fraction(q):
                return q[:, 0] / (q[:, 0] + q[:, 1]).clip(min=1e-10)

            observed = y["early"][m]
            q = fraction(p[model][m])
            old = fraction(p[ref][m])
            loss = (q - observed) ** 2
            base = (old - observed) ** 2
            rows.append(
                dict(
                    kind="order",
                    scope=scope,
                    delay=delay,
                    split=split,
                    target="early_given_hit",
                    model=model,
                    ref=ref,
                    n=m.sum(),
                    rounds=len(np.unique(t["r"][m])),
                    score=loss.mean(),
                    base=base.mean(),
                    observed=observed.mean(),
                    pred=q.mean(),
                    **ci(base - loss),
                )
            )


def evaluate(rows, d, t, y, masks, p, truth, delay, split):
    timing(rows, d, t, y, masks, p, delay, split)
    losses = {k: (v - truth) ** 2 for k, v in p.items()}
    print("score", delay, split, {name: round(float(v[:, 0].mean()), 6) for name, v in losses.items()}, flush=True)
    if split == "strict":
        calls(rows, d, t, y, p, delay)
        choices(rows, d, t, masks, delay)
    tests = (
        ("own", "base"),
        ("project", "own"),
        ("contact", "base"),
        ("sight", "contact"),
        ("project", "base"),
        ("project", "sight"),
        ("project", "stale"),
        ("project", "rotate"),
        ("race", "project"),
        ("race", "no_lane"),
        ("race", "fixed"),
        ("race", "independent"),
        ("independent", "project"),
    )
    for scope, m in masks.items():
        if not m.any():
            continue
        r = t["r"][m]
        meta = dict(scope=scope, delay=delay, split=split, n=len(r), rounds=len(np.unique(r)))
        ci = bootstrap(d, r)
        if split == "strict":
            lead = t["h"][m & y["early"]]
            lag = (t["h"] - t["loss"])[m & y["late"]]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: v[m].sum() for k, v in y.items()},
                    tie=t["tie"][m].sum(),
                    exact=t["exact"][m].sum(),
                    aligned=t["aligned"][m].sum(),
                    lead=np.median(lead) / 64 if len(lead) else np.nan,
                    lag=np.median(lag) / 64 if len(lag) else np.nan,
                )
            )
            for key in ("early", "late", "joint", "survive", "win"):
                q = p["sight"][m, list(y).index(key)]
                outcome = y[key][m]
                rows.append(
                    dict(
                        kind="residual",
                        model="sight",
                        **meta,
                        target=key,
                        pred=q.mean(),
                        observed=outcome.mean(),
                        **ci(outcome - q),
                    )
                )
        if scope not in (
            "all",
            "first",
            "clean",
            "quiet",
            "fired",
            "report",
            "choice",
            "t",
            "ct",
            "center",
            "afterkill",
        ):
            continue
        if split != "strict" and scope not in ("all", "first"):
            continue
        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if scope not in ("all", "quiet", "clean", "first") and (model, ref) not in (
                ("project", "sight"),
                ("race", "project"),
            ):
                continue
            for j, key in enumerate(y):
                if model == "race" and key not in ("early", "late", "joint"):
                    continue
                if "independent" in (model, ref) and key != "joint":
                    continue
                if scope != "all" and key not in ("early", "late", "joint", "win"):
                    continue
                loss = losses[model][m, j]
                base = losses[ref][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, j].mean(),
                        observed=truth[m, j].mean(),
                        **ci(base - loss),
                    )
                )


def main():
    d, z = load()
    b = read()
    q = link(z, b)
    cache = initial(b)
    rows = []
    for delay in (0, 16):
        t, pet, x, _ = assemble(d, z, q, delay, rows)
        t["base"] = x["both"]
        y = events(z, t, pet, delay)
        samples = sample(d, b, t, z, delay, cache)
        designs, masks = geometry(t, *samples, delay)
        truth = np.column_stack(list(y.values())).astype(float)
        group, plan = folds(d, t["r"])
        for split, cv in plan.items():
            use = {k: v for k, v in designs.items() if split == "strict" or k in ("base", "own", "sight", "project")}
            p = fit(use, truth, group, cv)
            evaluate(rows, d, t, y, masks, p, truth, delay, split)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
