"""Kosmochlor. Does coverage of a fallen teammate's last contact persist?

Development only, replay study. Search +0/+64/+128 Aragonite clocks for
live players with one estimated rival on screen. When such a player is
the unique next casualty within 64 ticks by opposing gunfire and has
a living teammate, use their latest qualifying snapshot. Keep one case
per death. This is a post-casualty forecast, conditional on that death.
Do not require the killer to be the rival on screen. The first available
Refugegrid pose strictly after death is the forecast time. Require an
active round with no additional death through that reading and an update
within 32 ticks. Account for faster trades separately. Post-plant updates
are allowed. Quiet means no gunfire or opposing gun damage received by the
fallen player in the last 32 ticks through their report. Busy is the rest.

All matching uses anonymous 5-degree friendly screen bearings and friendly
3D geometry. A report is estimated from demo camera, flash, static ray
and smoke proxies. No actual report, perception, intent or communication
is established. Freeze the focal player's last estimated bearing and
origin before death. At the two readings, intersect teammate reports with
this sector as in Omphacite. Matching means within eight degrees of any
probe. Controls use view direction with and without a screen gate, older
view directions and displaced reports. Rival identity, their survival and
whether the same teammate actually retains a sight line to the killer are
retrospective labels only. No hidden enemy state in the forecasts.

Prefix and Early use only the pre-death report. Assess these as
retrospective comparisons in the same selected cohort. Primary test
is post vs screens for a gun trade after reading within 96
ticks of death. Second test is persist vs both. Persist adds same-player
matching before and after death to both snapshot summaries. Compare the
previous report alone, firing, recent damage, centering, movement, team
numbers, gear and time controls. Timing is measured in ticks at 64 Hz.
Damage and fire responses are through tick 64 from death, after reading.
A counter is the enemy gun killing the trading player in the following
96 ticks after the trade. Safe requires the trader to survive those ticks
or to round end. All primary outcomes include no-action cases. Forecasts
are exploratory associations. No causal or live player advice claim.

At_trade starts a separate forecast at the public trade kill. Refit on
completed trades, scoring both the whole set and those with an enemy
still alive. Use side, numbers, elapsed time and the trader's last
sampled health and equipment at reading. Add last motion and readiness,
the trader's sampled lane markers, or friendly shots and incoming damage
through the trade tick. Counter and win are now conditional on a trade.
Only 96 ticks from the trade are allowed to observe a counter.

Strict excludes both teams, event and map. Teams permits map. Maps holds
out map alone. Tantalite ridge 300, train-only scales. Brier gains are
reference minus model. Intervals use 5000 paired series resamples with
fixed forecasts. Calls retain earliest qualifying reading per round,
highest score on ties, with median seconds to trade on true positives.
Replay examples use absolute reading ticks and one-based friendly slots.
"""

import numpy as np
import pandas as pd
from omphaciteview16 import (
    OUT,
    bank_read,
    bootstrap,
    first,
    folds,
    frame,
    load,
    logits,
    norm,
    scale,
    sight,
    window,
    wrap,
)
from scipy.special import expit

FILE = OUT / "kosmochlorview.csv"


def camera(x, clear):
    return clear & frame(x, x[:, :, 10] > 0)[1] & (x[:, :, 14, None] <= 0)


def cases(d, z, b, raw, fall, rows):
    rr, _, s, v, g, h, _ = raw.T
    kill = (s >= 0) & (v >= 0) & (g == 1) & (h == 1) & (s // 5 != v // 5)
    by = np.full_like(fall, -1)
    by[rr[kill], v[kill]] = s[kill]
    now = camera(z["x"][:, 0], z["seen"][:, 0])
    u, i = np.where(now.sum(2) == 1)
    r, tick = z["r"][u], z["tick"][u]
    losses = np.where(z["live"][u], fall[r] - tick[:, None], 10**9)
    loss = fall[r, i] - tick
    assert (loss > 0).all()
    own = (z["live"][u] & (np.arange(10)[None, :] // 5 == i[:, None] // 5)).sum(1)
    candidates = (loss <= 64) & ((losses <= loss[:, None]).sum(1) == 1) & (by[r, i] >= 0) & (own > 1)
    indices = np.flatnonzero(candidates)
    key = r * 10 + i
    order = indices[np.lexsort((z["age"][u[indices]], -tick[indices], key[indices]))]
    keep = order[np.unique(key[order], return_index=True)[1]]
    u, i = u[keep], i[keep]
    r, tick, loss = r[keep], tick[keep], loss[keep]
    death = tick + loss
    age = z["age"][u]
    pos = np.searchsorted(b["off"], age + loss, side="right")
    wait = b["off"][pos] - age - loss
    read = death + wait
    assert (wait > 0).all()
    eligible = (wait <= 32) & (b["remaining"][z["ix"][u]] > age + loss + wait)
    second = (losses[keep] <= ((loss + wait)[:, None])).sum(1) > 1
    killer = by[r, i]
    trade = (by[r, killer] >= 0) & (fall[r, killer] > death) & (fall[r, killer] <= death + 96)
    accept = eligible & ~second
    quiet = (z["activity"][u, i, 0] >= 32) & (z["activity"][u, i, 2] >= 32)
    for name, m in dict(
        candidates=age >= 0,
        accepted=accept,
        no_update=~eligible,
        intervening=eligible & second,
        quiet=quiet,
        busy=~quiet,
    ).items():
        rows.append(
            dict(
                kind="selection",
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                trades=trade[m].sum(),
                before=(trade[m] & (fall[r[m], killer[m]] <= read[m])).sum(),
                accepted=accept[m].sum(),
            )
        )
    print(
        "candidates",
        len(u),
        "accepted",
        accept.sum(),
        "early trades",
        (trade & (fall[r, killer] <= read)).sum(),
        flush=True,
    )
    post = b["x"][z["ix"][u[accept]], pos[accept]]
    u, i, r, tick, death, wait, killer, read, quiet = [
        v[accept] for v in (u, i, r, tick, death, wait, killer, read, quiet)
    ]
    team = np.arange(10)[None, :] // 5 == i[:, None] // 5
    mates = z["live"][u] & team & (np.arange(10)[None, :] != i[:, None])
    expected = z["live"][u] & (np.arange(10)[None, :] != i[:, None])
    np.testing.assert_array_equal(post[:, :, 5] > 0, expected)
    assert np.all(fall[r, killer] > read)
    meta = d.iloc[r].reset_index(drop=True)
    meta["seconds"] = z["sec"][u] + (read - tick) / 64
    latest = camera(post, sight(dict(cur=post, live=post[:, :, 5] > 0, frame=meta)))
    cur = z["x"][u, 0]
    seen = now[u]
    target = seen[np.arange(len(u)), i].argmax(1)
    assert (target // 5 != i // 5).all()
    return dict(
        u=u,
        i=i,
        r=r,
        tick=tick,
        death=death,
        wait=wait,
        killer=killer,
        read=read,
        quiet=quiet,
        mates=mates,
        cur=cur,
        post=post,
        seen=seen,
        latest=latest,
        target=target,
        by=by,
    )


def labels(t, z, raw, fall):
    r, i, killer, read, death = [t[k] for k in ("r", "i", "killer", "read", "death")]
    by = t["by"]
    n = len(r)
    a, e = window(raw, r, read, 96)
    _, moment, s, v, g, h, hp = e.T
    friend = (s >= 0) & (s // 5 == i[a] // 5)

    def onset(flag):
        out = np.full(n, 999)
        np.minimum.at(out, a[flag], moment[flag] - read[a[flag]])
        return out

    hit = onset(friend & (v == killer[a]) & (g == 1) & (h == 0) & (hp > 0))
    fire = onset(friend & (g == 1) & (h == 2))
    trade_at = onset(friend & (v == killer[a]) & (g == 1) & (h == 1))
    trade = trade_at + read <= death + 96
    trader = by[r, killer]
    check = (trader >= 0) & (fall[r, killer] <= death + 96)
    np.testing.assert_array_equal(check, trade)
    assert (trader[trade] != i[trade]).all()
    re_loss = fall[r, trader] - fall[r, killer]
    safe = trade & (re_loss > 96)
    counter = trade & (re_loss > 0) & (re_loss <= 96) & (by[r, trader] >= 0)
    w = np.arange(n)
    mates = t["mates"]

    def on_killer(screen):
        return screen[w[:, None], np.arange(10)[None, :], killer[:, None]] & mates

    before = on_killer(t["seen"])
    after = on_killer(t["latest"])
    held = before & after
    t.update(
        trade_at=trade_at,
        hit=hit,
        fire=fire,
        trader=trader,
        re_loss=re_loss,
        prior_line=before.any(1),
        new_line=after.any(1),
        correct=t["target"] == killer,
        paid_by_held=trade & held[w, trader],
        paid_by_new=trade & after[w, trader] & ~before[w, trader],
    )
    return dict(
        fire=fire + read <= death + 64,
        hit=hit + read <= death + 64,
        line=after.any(1),
        held=held.any(1),
        fast=trade_at <= 32,
        trade=trade,
        safe=safe,
        counter=counter,
        win=z["win"][t["u"]] != i // 5,
    )


def direction(az, el):
    a, e = np.deg2rad(az), np.deg2rad(el)
    return np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], axis=-1)


def reports(x, screen, allowed):
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body = x[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * x[:, :, 11]
    gap = body[:, None] - eye[:, :, None]
    yaw = np.rad2deg(np.arctan2(gap[..., 1], gap[..., 0]))
    pitch = np.rad2deg(np.arctan2(gap[..., 2], norm(gap[..., :2])))
    visible = screen & allowed[:, :, None]
    ix = np.argmin(np.where(visible, abs(wrap(yaw - x[:, :, None, 3])), np.inf), axis=2)

    def coarse(a):
        return np.where(visible.any(2), np.rint(np.take_along_axis(a, ix[:, :, None], 2)[:, :, 0] / 5) * 5, 0)

    return eye, coarse(yaw), coarse(pitch)


def matching(t):
    i = t["i"]
    w = np.arange(len(i))
    mates = t["mates"]
    cur = t["cur"]
    post = t["post"]
    eye, a, e = reports(cur, t["seen"], mates | (np.arange(10)[None, :] == i[:, None]))
    new_eye, b, f = reports(post, t["latest"], mates)
    probes = np.array([128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
    points = eye[w, i, None] + direction(a, e)[w, i, None] * probes[None, :, None]
    before = mates & t["seen"].any(2)
    after = mates & t["latest"].any(2)

    def match(origins, rays, allowed):
        delta = points[:, None] - origins[:, :, None]
        distance = norm(delta)
        eligible = (distance >= 64) & (distance <= 3072) & allowed[:, :, None]
        cos = (delta * rays[:, :, None]).sum(-1) / distance.clip(min=1)
        err = np.rad2deg(np.arccos(np.where(eligible, cos, -1).max(-1).clip(-1, 1)))
        return err <= 8

    pre = match(eye, direction(a, e), before)
    current = match(new_eye, direction(b, f), after)
    gaze = match(new_eye, direction(post[:, :, 3], -post[:, :, 4]), after)
    prior = match(new_eye, direction(cur[:, :, 3], -cur[:, :, 4]), after)
    ready = match(new_eye, direction(post[:, :, 3], -post[:, :, 4]), mates)
    wrong = match(new_eye, direction(b + np.random.default_rng(16).choice([-45, 45], b.shape), f), after)
    return dict(before=before, after=after, pre=pre, current=current, gaze=gaze, prior=prior, ready=ready, wrong=wrong)


def history(raw, t):
    r, read = t["r"], t["read"]
    a, e = window(raw, r, read - 32, 32)
    _, tick, s, v, g, h, hp = e.T

    def bank(who, flag):
        out = np.zeros((len(r), 10), bool)
        out[a[flag], who[flag]] = True
        return out & t["mates"]

    gun = (g == 1) & (s >= 0) & (h == 2)
    hit = (g == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (h == 0) & (hp > 0)
    fire = bank(s, gun)
    hurt = bank(v, hit)
    since = bank(s, gun & (tick > t["death"][a]))
    return fire, hurt, since


def features(t, z, raw):
    u, i, r, read, cur, post, mates = [t[k] for k in ("u", "i", "r", "read", "cur", "post", "mates")]
    w = np.arange(len(i))
    old = z["x"][u, 1]
    base_fire = z["activity"][u, :, 0] < 32
    base_hurt = z["activity"][u, :, 2] < 32
    fire, hurt, since = history(raw, t)
    q = t["quiet"]
    prior_age = t["death"] - t["tick"]
    dt = read - t["tick"]
    speed = norm(cur[:, :, :2] - old[:, :, :2]) * 4
    shift = norm(post[:, :, :2] - cur[:, :, :2]) * 64 / dt[:, None]
    turn = abs(wrap(post[:, :, 3] - cur[:, :, 3])).clip(max=90)

    def total(x):
        return (mates * x).sum(1)

    own = mates.sum(1)
    other = z["live"][u].sum(1) - own - 1
    nearest = np.where(mates, norm(cur[:, :, :3] - cur[w, i, None, :3]), np.inf).min(1)
    gap = cur[w, t["target"], :2] - cur[w, i, :2]
    offset = abs(wrap(np.rad2deg(np.arctan2(gap[:, 1], gap[:, 0])) - cur[w, i, 3]))
    m = matching(t)
    before, after, pre, current = [m[k] for k in ("before", "after", "pre", "current")]
    did = pre & current
    prior = np.c_[
        i // 5,
        z["sec"][u],
        own,
        other,
        z["age"][u] == 0,
        z["age"][u] == 128,
        cur[w, i, 5],
        cur[w, i, 7],
        offset.clip(max=30),
        offset <= 5,
        q,
        base_fire[w, i],
        base_hurt[w, i],
        speed[w, i],
        nearest.clip(max=2000),
        total(cur[:, :, 5]),
        total(cur[:, :, 7]),
        total(speed) / own,
        total(base_fire),
        total(base_hurt),
    ]

    def summary(lock, gun):
        return np.c_[lock.any(1), lock.sum(1), (lock & gun).any(1)]

    prefix = np.c_[prior, summary(before, base_fire)]
    before_match = summary(pre, base_fire)
    after_match = summary(current, fire)
    action = np.c_[
        prior,
        prior_age,
        t["wait"],
        total(post[:, :, 5]),
        total(post[:, :, 7]),
        total(shift) / own,
        total(turn) / own,
        total(post[:, :, 9] > 0),
        total(post[:, :, 14] > 0),
        total(fire),
        total(hurt),
        total(since),
    ]
    screens = np.c_[action, summary(before, base_fire), summary(after, fire), (before & after).any(1)]
    both = np.c_[screens, before_match, after_match]
    x = dict(
        prefix=prefix,
        early=np.c_[prefix, before_match],
        action=action,
        screens=screens,
        pre=np.c_[screens, before_match],
        post=np.c_[screens, after_match],
        both=both,
        persist=np.c_[both, summary(did, fire)],
        ready=np.c_[action, summary(m["ready"], fire)],
    )
    for key in ("gaze", "prior", "wrong"):
        x[key] = np.c_[screens, summary(m[key], fire)]
    key = r * 2 + i // 5

    def unique(case):
        ids = np.lexsort((i, read, case))
        return np.isin(w, ids[np.unique(case[ids], return_index=True)[1]])

    retained = did.any(1)
    added = current.any(1) & ~pre.any(1)
    lost = pre.any(1) & ~current.any(1)
    none = ~pre.any(1) & ~current.any(1)
    masks = dict(
        all=r >= 0,
        quiet=q,
        busy=~q,
        silent=~fire.any(1),
        no_reply=~since.any(1),
        round_first=unique(r),
        side_first=unique(key),
        t=i < 5,
        ct=i >= 5,
        rapid=prior_age <= 16,
        slow=prior_age > 16,
        immediate=t["wait"] <= 8,
        delayed=t["wait"] > 8,
        anchor=z["age"][u] == 0,
        later=z["age"][u] > 0,
        pre=pre.any(1),
        post=current.any(1),
        persist=retained,
        acquired=added,
        lost=lost,
        neither=none,
        different=pre.any(1) & current.any(1) & ~retained,
        current_screen=after.any(1),
        unmatched=after.any(1) & ~current.any(1),
        killer_was_contact=t["correct"],
        another_killer=~t["correct"],
    )
    for k, subset in dict(quiet=q, busy=~q, silent=~fire.any(1)).items():
        for name in ("pre", "post", "persist", "acquired", "lost", "neither"):
            masks[k + "_" + name] = subset & masks[name]
    t.update(
        contacts=m,
        agree=retained,
        added=added,
        matched=current.any(1),
        offset=offset,
        pre_gap=prior_age,
        slots=did,
        paid_by_match=masks["post"] & current[w, t["trader"]],
    )
    assert all(np.isfinite(v).all() for v in x.values())
    return x, masks


def fit(x, y, cv, group):
    p = {k: np.full_like(y, np.nan) for k in x}
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(next(iter(p.values()))[te]).all()
        for key, design in x.items():
            v, z = scale(design, tr, te)
            p[key][te] = expit(z @ logits(v, y[tr], steps=18))
    assert all(np.isfinite(q).all() for q in p.values())
    return p


def calls(rows, d, t, y, masks, p):
    r = t["r"]
    j = list(y).index("trade")
    for model in ("screens", "post", "persist", "gaze"):
        q = p[model][:, j]
        for cut in (0.15, 0.25, 0.35, 0.5):
            idx = first(r, t["read"], q, q >= cut)
            if not len(idx):
                continue
            hit = idx[y["trade"][idx]]
            rows.append(
                dict(
                    kind="call",
                    scope="all",
                    split="strict",
                    model=model,
                    target="trade",
                    cut=cut,
                    rounds=len(np.unique(r)),
                    n=len(idx),
                    hits=len(hit),
                    miss=len(idx) - len(hit),
                    observed=len(hit) / len(idx),
                    pred=q[idx].mean(),
                    lead=np.median(t["trade_at"][hit]) / 64 if len(hit) else np.nan,
                    safe=y["safe"][idx].sum(),
                    counter=y["counter"][idx].sum(),
                    win=y["win"][idx].sum(),
                )
            )
            if model != "post" or cut != 0.25:
                continue
            for label, select in dict(
                safe=y["safe"], miss=~y["trade"], counter=y["counter"], quiet=t["quiet"] & y["trade"]
            ).items():
                candidates = idx[select[idx] & t["matched"][idx]]
                if not len(candidates):
                    continue
                k = candidates[np.argmax(q[candidates])]
                ex = d.iloc[r[k]]
                print(
                    "replay",
                    label,
                    ex.pair,
                    ex["map"],
                    ex["round"],
                    int(t["read"][k]),
                    "CT" if t["i"][k] >= 5 else "T",
                    t["i"][k] % 5 + 1,
                    {name: round(float(p[name][k, j]), 4) for name in ("action", "screens", "post", "persist", "gaze")},
                    {
                        name: int(t[name][k])
                        for name in ("pre_gap", "wait", "trade_at", "hit", "agree", "added", "correct", "paid_by_held")
                    },
                    "trader",
                    t["trader"][k] % 5 + 1 if y["trade"][k] else 0,
                    "counter_delay",
                    int(t["re_loss"][k]) if y["counter"][k] else 0,
                    "win",
                    int(y["win"][k]),
                    flush=True,
                )


def evaluate(rows, d, t, y, truth, masks, p, split):
    if split == "strict":
        calls(rows, d, t, y, masks, p)
    errors = {k: (q - truth) ** 2 for k, q in p.items()}
    j = list(y).index("trade")
    print(split, {k: round(float(v[:, j].mean()), 6) for k, v in errors.items()}, flush=True)
    contrasts = (
        ("early", "prefix"),
        ("screens", "action"),
        ("gaze", "action"),
        ("post", "action"),
        ("post", "screens"),
        ("post", "pre"),
        ("post", "wrong"),
        ("gaze", "screens"),
        ("gaze", "prior"),
        ("post", "gaze"),
        ("ready", "action"),
        ("both", "post"),
        ("persist", "both"),
        ("persist", "screens"),
    )
    for scope, m in masks.items():
        n = int(m.sum())
        if not n:
            continue
        meta = dict(scope=scope, n=n, rounds=len(np.unique(t["r"][m])), split=split)
        ci = bootstrap(d, t["r"][m])
        if split == "strict":
            paid = m & y["trade"]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: v[m].sum() for k, v in y.items()},
                    correct=t["correct"][m].sum(),
                    prior_line=t["prior_line"][m].sum(),
                    held_trader=t["paid_by_held"][m].sum(),
                    new_trader=t["paid_by_new"][m].sum(),
                    matched_trader=t["paid_by_match"][paid].sum(),
                    lead=np.median(t["trade_at"][paid]) / 64 if paid.any() else np.nan,
                    wait=np.median(t["wait"][m]),
                    gap=np.median(t["pre_gap"][m]),
                )
            )
            for target in ("trade", "safe", "counter", "win"):
                b = p["screens"][:, list(y).index(target)][m]
                z = y[target][m]
                rows.append(
                    dict(
                        kind="residual",
                        **meta,
                        target=target,
                        model="screens",
                        observed=z.mean(),
                        pred=b.mean(),
                        **ci(z - b),
                    )
                )
        if scope not in (
            "all",
            "quiet",
            "busy",
            "silent",
            "round_first",
            "side_first",
            "rapid",
            "slow",
            "immediate",
            "delayed",
            "anchor",
            "later",
            "no_reply",
            "t",
            "ct",
        ):
            continue
        if split != "strict" and scope not in ("all", "quiet", "busy", "round_first"):
            continue
        for model, ref in contrasts:
            if scope not in ("all", "quiet", "busy") and (model, ref) not in (
                ("post", "screens"),
                ("persist", "both"),
                ("early", "prefix"),
            ):
                continue
            if split != "strict" and scope != "all" and model not in ("post", "persist"):
                continue
            for index, key in enumerate(y):
                if scope != "all" and key not in ("trade", "safe", "counter", "win", "hit"):
                    continue
                if scope not in ("all", "quiet", "busy") and key not in ("trade", "safe", "win"):
                    continue
                if model == "early" and key not in ("trade", "safe", "line", "held", "win"):
                    continue
                loss = errors[model][m, index]
                base = errors[ref][m, index]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, index].mean(),
                        observed=truth[m, index].mean(),
                        **ci(base - loss),
                    )
                )


def counterfit(rows, t, y, d, raw, fall):
    """Fresh forecasts triggered by the trade kill itself."""
    j = np.flatnonzero(y["trade"])
    r = t["r"][j]
    stamp = t["read"][j] + t["trade_at"][j]
    who = t["trader"][j]
    assert (who // 5 == t["i"][j] // 5).all()
    w = np.arange(len(j))
    side = who // 5
    friendly = side[:, None] == np.arange(10)[None, :] // 5
    live = (fall[r] > stamp[:, None]) & (t["post"][j, :, 5] > 0)
    assert live[w, who].all()
    mates = live & friendly & (np.arange(10)[None, :] != who[:, None])
    own = (live & friendly).sum(1)
    other = (live & ~friendly).sum(1)
    post = t["post"][j]
    actor = post[w, who]
    old = t["cur"][j, who]
    speed = norm(actor[:, :2] - old[:, :2]) * 64 / (t["read"][j] - t["tick"][j])
    turn = abs(wrap(actor[:, 3] - old[:, 3]))
    a, e = window(raw, r, stamp - 32, 32)
    _, tick, s, v, g, h, p = e.T
    hit = (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (g == 1) & (h == 0) & (p > 0)
    gun = (s >= 0) & (g == 1) & (h == 2)

    def count(flag):
        return np.bincount(a[flag], minlength=len(r))

    recent = tick > stamp[a] - 16
    shots = count(gun & (s == who[a]))
    hurt = count(hit & (v == who[a]))
    late = count(hit & recent & (v == who[a]))
    ally = count(hit & (v // 5 == side[a]) & (v != who[a]))
    team_guns = count(gun & (s // 5 == side[a]) & (s != who[a]))
    m = t["contacts"]
    pre = m["pre"][j, who]
    matched = m["current"][j, who]
    watch = m["after"][j, who]
    other_line = (m["after"][j] & ~m["current"][j] & mates).any(1)
    cover = (m["current"][j] & mates).any(1)
    cohort = np.c_[side, own, other, (other == 0), t["trade_at"][j], actor[:, 5], actor[:, 7]]
    move = np.c_[cohort, speed, turn.clip(max=80), actor[:, 8], actor[:, 10] > 0]
    lane = np.c_[pre, matched, watch, pre & matched, other_line, cover]
    history = np.c_[shots.clip(max=10), hurt > 0, late > 0, ally > 0, team_guns > 0]
    x = dict(
        clock=cohort, move=move, lane=np.c_[move, lane], update=np.c_[move, history], joint=np.c_[move, lane, history]
    )
    labels = dict(counter=y["counter"][j], win=y["win"][j])
    truth = np.column_stack(list(labels.values())).astype(float)
    print("trades", len(j), "active", np.sum(other > 0), "counters", labels["counter"].sum(), flush=True)
    group, plan = folds(d, r)
    for split, cv in plan.items():
        p = fit(x, truth, cv, group)
        for scope, mask in dict(traded=other >= 0, active=other > 0).items():
            meta = dict(split=split, scope=scope, n=mask.sum(), rounds=len(np.unique(r[mask])))
            ci = bootstrap(d, r[mask])
            for model, ref in (("move", "clock"), ("lane", "move"), ("update", "move"), ("joint", "update")):
                for col, key in enumerate(labels):
                    z = truth[mask, col]
                    q = p[model][mask, col]
                    loss = (q - z) ** 2
                    base = (p[ref][mask, col] - z) ** 2
                    rows.append(
                        dict(
                            kind="at_trade",
                            **meta,
                            target=key,
                            model=model,
                            ref=ref,
                            score=loss.mean(),
                            base=base.mean(),
                            pred=q.mean(),
                            observed=z.mean(),
                            **ci(base - loss),
                        )
                    )
        if split == "strict":
            for scope, cond in dict(
                held=pre & matched,
                current=matched,
                other_line=other_line,
                no_other=~other_line,
                injured=hurt > 0,
                clear=hurt == 0,
            ).items():
                mask = (other > 0) & cond
                if not mask.any():
                    continue
                z = labels["counter"][mask]
                q = p["move"][mask, 0]
                rows.append(
                    dict(
                        kind="at_trade_group",
                        split=split,
                        scope=scope,
                        n=mask.sum(),
                        rounds=len(np.unique(r[mask])),
                        target="counter",
                        model="move",
                        pred=q.mean(),
                        observed=z.mean(),
                        counter=z.sum(),
                        win=labels["win"][mask].sum(),
                        **bootstrap(d, r[mask])(z - q),
                    )
                )


def main():
    d, _, b, raw, fall = load()
    z = bank_read()
    rows = []
    t = cases(d, z, b, raw, fall, rows)
    y = labels(t, z, raw, fall)
    x, masks = features(t, z, raw)
    truth = np.column_stack(list(y.values())).astype(float)
    group, plan = folds(d, t["r"])
    for split, cv in plan.items():
        p = fit(x, truth, cv, group)
        evaluate(rows, d, t, y, truth, masks, p, split)
    counterfit(rows, t, y, d, raw, fall)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
