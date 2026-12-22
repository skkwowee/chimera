"""Allanite. Which way will the next dangerous contact come from?

Development replay only. Freeze at +16 ticks following opposing gun
kills from Dahlia. Require a living killer and opposing survivor at the
update, active round, no personal gun HP exchange since the kill. No
eligibility requirement after that. Primary: summed five-category Brier
for the first incoming gun damage before outgoing through kill +128,
in quadrants relative to updated yaw, versus no such event. Ties across
sources or directions count as none. Direction labels use the latest
8-tick sample strictly before the actual hit and are never inputs.
Second requires 64 ticks lead from the update. Half requires 32.
Early outcomes remain failures. Eligibility clocks can overlap.

Player inputs are friendly telemetry, public roster, possible screens
and anonymous sector proxies from demo gunfire and step reports.
Use binary occupancy per channel, sector and 125ms. Remove a time bin
when an in-range ally emits that type of sound. Exclude self as
source; mute comparisons also drop entire bins with a personal shot. Assume
localization in four listener-relative quadrants at 1100/2000 units for
step/gun with interpolation between poses available at forecast. No
wall attenuation or engine audibility model for hearing. No enemy identity, activity or
position outside estimated reports. Visibility uses map rays, smoke,
scope, flash and FOV. None of this establishes perception or intent.

The main comparison adds personal post-kill sectors at fixed counts,
own movement, aim, prior sector and potentially seen bearings. Control
models replace only those new directions. No future replay samples
enter predictors. Held development teams, tournament and map in Strict.
Series intervals conditional on fits. Same_risk holds the unsigned
event mass fixed, replacing only conditional sector shares. For delayed
outcomes these shares still come from all first incoming harms, as a
persistence check. Raw frequency rows summarize post hoc behavior. Positive gains lower Brier except
alerts where they give observed minus predicted at first calls per round.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalbank16 import geometry
from varisciteview16 import ridge


def tracks(t):
    idx = []
    x = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            idx.append(f["ix"])
            x.append(f["x"])
    ids = np.concatenate(idx)
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(ids)))
    x = np.concatenate(x)[ids.argsort()[t["idx"]]]
    np.testing.assert_allclose(x[:, [1, 3]], t["x"])
    return x


def sector(vec, yaw):
    return (((np.rad2deg(np.arctan2(vec[..., 1], vec[..., 0])) - yaw + 45) % 360) // 90).astype(int) % 4


def prep():
    d = development()[0]
    t, ev = load()
    x = tracks(t)
    n = len(x)
    row = np.arange(n)
    r = t["r"]
    i = t["i"]
    tick = t["tick"]
    now = x[:, 5]
    live = now[:, :, 5] > 0
    friend = np.arange(10) // 5 == i[:, None] // 5
    candidate = live[row, i] & (live & ~friend).any(1)
    ally = live & friend & (np.arange(10) != i[:, None])
    gap = norm(now[:, :, :3] - now[row, i, None, :3])
    peer = np.where(ally.any(1), np.where(ally, gap, 9999).argmin(1), i)
    # Channels x time (oldest first) x quadrant relative to pause yaw.
    reports = np.zeros((n, 2, 2, 4, 4), bool)
    activity = np.zeros((n, 10, 2, 4), bool)
    source_audit = np.zeros((n, 2, 10, 4), bool)
    hurt, deal, dead, fire = np.full((4, n), 999)
    direction = np.full(n, -1)
    attacker = np.full(n, -1)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    old_screen = t["geom"][:, 1, :, :, 3] > 0
    view = geometry(d, x[:, 5:6], r, t["seconds"][:, None] + 0.25)[:, 0]
    for w in np.flatnonzero(candidate):
        _, ts, s, j, gun, kind, dmg = ev[lo[w] : hi[w]].T
        dt = ts - tick[w]
        hp = (s >= 0) & (j >= 0) & (s // 5 != j // 5) & (gun == 1) & (kind == 0) & (dmg > 0)
        who = i[w]
        if ((dt > 0) & (dt <= 16) & hp & ((s == who) | (j == who))).any():
            candidate[w] = False
            continue
        shot = (s >= 0) & (kind == 2) & (gun == 1)
        take = (s >= 0) & (dt > -16) & (dt <= 16) & (shot | (kind == 3))
        at = dt[take]
        slot = s[take]
        sound = shot[take].astype(int)
        bins = (at + 15) // 8
        activity[w, slot, sound, bins] = True
        low = at // 8 + 3
        high = np.minimum(low + 1, 5)
        frac = (at % 8) / 8
        source = x[w, low, :, :3] * (1 - frac[:, None, None]) + x[w, high, :, :3] * frac[:, None, None]
        for idx, ear in enumerate((who, peer[w])):
            v = source[np.arange(len(slot)), slot] - source[:, ear]
            close = (ear != slot) & (norm(v) <= np.where(sound, 2000, 1100))
            side = sector(v, now[w, who, 3])
            attached = close & (slot // 5 == ear // 5)
            hide = np.bincount((4 * sound + bins)[attached], minlength=8) > 0
            m = close & ~hide[4 * sound + bins]
            reports[w, idx, sound[m], bins[m], side[m]] = True

            if idx == 0:
                update = m & (at > 0)
                source_audit[w, sound[update], slot[update], side[update]] = True

        # Outcomes only below this point.
        future = (dt > 16) & (dt <= 128)
        incoming = hp & future & (j == who)
        hurt[w] = dt[incoming].min(initial=999)
        deal[w] = dt[future & hp & (s == who)].min(initial=999)
        dead[w] = dt[future & (kind == 1) & (j == who)].min(initial=999)
        fire[w] = dt[future & shot & (s == who)].min(initial=999)
        if hurt[w] < deal[w]:
            attackers = np.unique(s[incoming & (dt == hurt[w])])
            if len(attackers) == 1:
                source = attackers[0]
                attacker[w] = source
                pose = x[w, 3 + (hurt[w] - 1) // 8]
                if pose[source, 5] > 0 and pose[who, 5] > 0:
                    direction[w] = sector(pose[source, :2] - pose[who, :2], now[w, who, 3])
    use = np.flatnonzero(candidate)
    print(
        "opportunities", len(use), "dropped bearing", ((direction[use] < 0) & (hurt[use] < deal[use])).sum(), flush=True
    )
    context = dict(
        now=now,
        past=x[:, 3],
        prior=x[:, 1],
        ready=t["weapon"][:, 1],
        geom=view,
        old_screen=old_screen,
        ally=ally,
        friend=friend,
        peer=peer,
        activity=activity,
        live=live,
        seconds=t["seconds"] + 0.25,
        report=reports,
        r=r,
        clock=tick + 16,
        i=i,
    )
    truth = dict(
        hurt=hurt - 16,
        deal=deal - 16,
        fire=fire - 16,
        death=dead - 16,
        label=direction,
        who=attacker,
        source=source_audit,
        win=(i < 5) == d.win.to_numpy()[r],
        later=x[:, 9],
    )
    return d, {k: v[use] for k, v in context.items()}, {k: v[use] for k, v in truth.items()}


def columns(t):
    x = t["now"]
    old = t["past"]
    i = t["i"]
    n = len(i)
    row = np.arange(n)
    own = x[row, i]
    start = old[row, i]
    earlier = t["prior"][row, i]
    ally = t["ally"]
    enemy = ~t["friend"]
    near = np.exp(-norm(x[:, :, :3] - own[:, None, :3]) / 500) * ally
    live = t["live"]
    activity = t["activity"]
    marked = t["geom"]
    shown = (marked[:, :, :, 3] > 0) & enemy[:, None, :]
    seen = shown[row, i]
    shared = (shown & ally[:, :, None]).any(1)
    oldsee = t["old_screen"][row, i] & enemy
    move = own[:, :3] - start[:, :3]
    last = start[:, :3] - earlier[:, :3]
    angle = np.deg2rad(own[:, 3] - start[:, 3])
    prior = np.deg2rad(start[:, 3] - earlier[:, 3])
    weapon = t["ready"][row, i]
    kit = np.c_[
        np.ones(n),
        i < 5,
        t["seconds"] / 90,
        own[:, 13],
        (enemy & live).sum(1) / 5,
        ally.sum(1) / 4,
        own[:, 5] / 100,
        own[:, 6] / 100,
        own[:, 7] / 5000,
        own[:, 8].clip(0, 30) / 30,
        own[:, 8] <= 0,
        own[:, 9:12],
        own[:, 14] / 4,
        start[:, 14] > 0,
        start[:, 8] / 30,
        np.isin(weapon, ["awp", "ssg08"]),
        np.isin(weapon, ["ak47", "m4a1", "m4a1_silencer", "aug", "sg556"]),
        activity[row, i].reshape(n, -1),
        norm(move) / 62.5,
        norm(last) / 62.5,
        np.sin(angle),
        np.cos(angle),
        np.sin(prior),
        np.cos(prior),
        (norm(move) < 12) & (norm(last) > 30),
        own[:, 4] / 90,
        near.sum(1),
        near.max(1),
        ((x[:, :, 8] > 0) * near).max(1),
        (activity[:, :, :, 2:].any((2, 3)) * near).max(1),
    ]

    def bearing(x):
        return sector(x[:, :, :2] - x[row, i, None, :2], own[:, None, 3])

    now = bearing(x)
    oldangle = bearing(old)

    def flags(v, weight):
        return (np.eye(4)[v] * weight[:, :, None]).max(1)

    screen = np.c_[
        seen.sum(1),
        shared.sum(1),
        oldsee.sum(1),
        flags(now, seen),
        flags(oldangle, oldsee),
        flags(now, shared),
        flags(now, near),
        flags(now, marked[row, i, :, 6] * seen),
        flags(now, marked[row, i, :, 7] * seen),
    ]
    # No actor identity shared between current and earlier observations.
    reports = t["report"].astype(float)
    pre = reports[:, 0, :, :2]
    post = reports[:, 0, :, 2:]
    donor = reports[:, 1, :, 2:]

    def counts(bits):
        return np.c_[bits.sum(3).reshape(n, -1), bits.any(2).sum(2)]

    def location(bits):
        return bits.reshape(n, -1)

    def direction(bits):
        return np.c_[location(bits), bits.any(2).reshape(n, -1)]

    controls = np.c_[kit, screen, counts(pre), counts(post), direction(pre)]

    # Signed movement as controls relative to gaze at forecast.
    def relative(delta):
        yaw = np.deg2rad(own[:, 3])
        return (
            np.c_[
                np.cos(yaw) * delta[:, 0] + np.sin(yaw) * delta[:, 1],
                np.cos(yaw) * delta[:, 1] - np.sin(yaw) * delta[:, 0],
            ]
            / 62.5
        )

    controls = np.c_[controls, relative(move), relative(last)]
    base = dict(
        plain=np.c_[kit, screen, relative(move), relative(last)],
        counts=controls,
        post=np.c_[controls, direction(post)],
        step=np.c_[controls, direction(post[:, :1])],
        gun=np.c_[controls, direction(post[:, 1:])],
        first=np.c_[controls, direction(post[:, :, :1])],
        second=np.c_[controls, direction(post[:, :, 1:])],
        donor=np.c_[controls, direction(donor)],
        both=np.c_[controls, direction(post), direction(donor)],
    )
    # Conservative delivery sensitivity: remove all reports from own gun
    # bins, both pre/post, including report counts. Own activity is known.
    muted = reports[:, 0] * ~activity[row, i, 1, None, :, None]
    quiet_before, quiet_after = muted[:, :, :2], muted[:, :, 2:]
    base["mute_count"] = np.c_[
        kit, screen, counts(quiet_before), counts(quiet_after), direction(quiet_before), relative(move), relative(last)
    ]
    base["mute_post"] = np.c_[base["mute_count"], direction(quiet_after)]
    mask = dict(
        all=row >= 0,
        hidden=~seen.any(1),
        team=~(seen | shared).any(1),
        no_ally=~ally.any(1),
        strict=~(seen | shared).any(1) & ~activity[row, i, 1, 2:].any(1),
        alone=t["peer"] == i,
        with_peer=t["peer"] != i,
        flashed=own[:, 14] > 0,
    )
    t.update(seen=seen, shared=shared, post=post, pre=pre, turn=np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle))))
    return base, mask


def labels(t, y):
    row = np.arange(len(y["hurt"]))
    outcomes = {}
    danger = y["label"] >= 0
    for key, m in dict(
        any=danger,
        half=y["hurt"] >= 32,
        second=y["hurt"] >= 64,
        denied=y["fire"] > y["hurt"],
        falls=y["death"] <= 112,
        safe=y["death"] > 112,
    ).items():
        q = np.zeros((len(row), 4))
        use = m & danger
        q[row[use], y["label"][use]] = 1
        outcomes[key] = q
    return outcomes


def fit(d, t, y, x, z):
    r = t["r"]
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(g, return_index=True, return_inverse=True)
    demo = r[ix]
    arena = d["map"].to_numpy()[demo]
    folds = dict(
        strict=list(partners(d, demo, 0, "both", True)),
        teams=list(partners(d, demo, 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for sets in folds.values():
        assert (sum(q.astype(int) for _, q in sets) == 1).all()
    out = {k: {} for k in folds}
    # Randomize personal sector origin for each row, then refit the control.
    n = len(r)
    bins = t["post"]
    rng = np.random.default_rng(52)
    shifted = np.take_along_axis(bins, ((np.arange(4) + rng.integers(0, 4, (n, 1))) % 4)[:, None, None, :], 3)
    x["shuffle"] = np.c_[x["counts"], shifted.reshape(n, -1), shifted.any(2).reshape(n, -1)]
    self_fire = t["activity"][np.arange(n), t["i"], 1, 2:]
    masked = bins * ~self_fire[:, None, :, None]
    x["masked"] = np.c_[x["counts"], masked.reshape(n, -1), masked.any(2).reshape(n, -1)]
    # Joint ridge outputs fit independently from the same design.
    target = np.c_[np.column_stack(list(z.values())), y["win"], y["death"] <= 112, y["deal"] < y["hurt"]]
    direct = len(z) * 4
    for name, m in x.items():
        p = ridge(m, target, r >= 0, b, folds, 65, True)
        q = ridge(m, z["any"], y["label"] >= 0, b, folds, 70, True)
        for split in folds:
            raw = p[split][:, :direct].reshape(n, -1, 4)
            prob = raw.clip(0, 1)
            prob = prob / prob.sum(2, keepdims=True).clip(min=1)
            w = q[split].clip(0.001, 1)
            out[split][name] = dict(
                p=prob,
                occ=raw.sum(2).clip(0, 1),
                conditional=w / w.sum(1, keepdims=True),
                s=p[split][:, direct:].clip(0, 1),
            )
    return out


def full(p):
    return np.c_[p, 1 - p.sum(1)]


def compare(d, t, y, z, masks, pred, rows):
    r = t["r"]
    for split, forms in pred.items():
        for scope in ("all", "team", "hidden", "strict", "with_peer", "flashed"):
            if split != "strict" and scope not in ("all", "team"):
                continue
            use = masks[scope]
            ci = bootstrap(d, r[use])
            for j, (name, target) in enumerate(z.items()):
                if name != "any" and (scope not in ("all", "team") or split != "strict"):
                    continue
                label = target[use]
                for kind in ("joint", "same_risk", "risk"):
                    if kind != "joint" and (scope not in ("all", "team") or name not in ("any", "second")):
                        continue
                    refmass = forms["counts"]["occ"][use, j]
                    loss = {}
                    for key, f in forms.items():
                        if kind == "risk":
                            loss[key] = (f["occ"][use, j] - label.sum(1)) ** 2
                        else:
                            mass = forms["mute_count"]["occ"][use, j] if key.startswith("mute_") else refmass
                            p = f["p"][use, j] if kind == "joint" else mass[:, None] * f["conditional"][use]
                            loss[key] = ((full(p) - full(label)) ** 2).sum(1)
                    if kind in ("joint", "same_risk") and name == "any" and scope in ("all", "team"):
                        err = loss["mute_post"]
                        rows.append(
                            dict(
                                scope=scope,
                                split=split,
                                endpoint=name,
                                method="mute_" + kind,
                                ref="mute_count",
                                n=use.sum(),
                                events=label.sum(),
                                brier=err.mean(),
                                base=loss["mute_count"].mean(),
                                **ci(loss["mute_count"] - err),
                            )
                        )
                    err = loss["post"]
                    for ref in loss:
                        if ref == "post" or ref.startswith("mute_"):
                            continue
                        if ref not in ("counts", "donor", "step", "gun") and (
                            scope not in ("all", "team") or name != "any" or split != "strict"
                        ):
                            continue
                        if name != "any" and ref != "counts":
                            continue
                        rows.append(
                            dict(
                                scope=scope,
                                split=split,
                                endpoint=name,
                                method=kind,
                                ref=ref,
                                n=use.sum(),
                                events=label.sum(),
                                brier=err.mean(),
                                base=loss[ref].mean(),
                                **ci(loss[ref] - err),
                            )
                        )
            if split == "strict" and scope in ("all", "team"):
                for j, (key, truth) in enumerate(
                    dict(win=y["win"], death=y["death"] <= 112, deal=y["deal"] < y["hurt"]).items()
                ):
                    a = (forms["post"]["s"][use, j] - truth[use]) ** 2
                    b = (forms["counts"]["s"][use, j] - truth[use]) ** 2
                    rows.append(
                        dict(
                            scope=scope,
                            split=split,
                            endpoint=key,
                            method="binary",
                            ref="counts",
                            n=use.sum(),
                            events=truth[use].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def movement(d, t, y, z, masks, rows):
    n = len(t["i"])
    row = np.arange(n)
    now = t["now"][row, t["i"]]
    after = y["later"][row, t["i"]]

    def wrap(a):
        return (a + 180) % 360 - 180

    yaw = wrap(after[:, 3] - now[:, 3])
    observed = after[:, 5] > 0
    sign = np.sign(yaw) * ((np.abs(yaw) >= 12) & (np.abs(yaw) <= 150) & observed)
    previous = np.sign(t["turn"]) * ((abs(t["turn"]) >= 12) & (abs(t["turn"]) <= 150))
    for k, channel in enumerate(("step", "gun")):
        # Single off-axis report side, not necessarily one source.
        post = t["post"][:, k].any(1)
        old = t["pre"][:, k].any(1)
        side = post[:, 1].astype(int) - post[:, 3]
        other = t["post"][:, 1 - k].any((1, 2))
        fresh = (side != 0) & ~old[:, 1] & ~old[:, 3]
        for name, eligible in dict(
            all=side != 0,
            hidden=(side != 0) & masks["team"],
            fresh=fresh & masks["team"],
            stable=fresh & masks["team"] & (abs(t["turn"]) < 12) & ~other,
        ).items():
            ids = np.flatnonzero(eligible)
            if len(ids) < 10:
                continue
            good = np.where(side > 0, 1, 3)
            cross = 4 - good
            incoming = z["any"][row, good]
            opposite = z["any"][row, cross]
            direction = side * sign
            ci = bootstrap(d, t["r"][ids])
            for test, diff in dict(
                turn=direction,
                prior_adjusted=direction - side * previous,
                before=direction * (y["hurt"] > 32),
                harm=incoming - opposite,
                second=(incoming - opposite) * (y["hurt"] >= 64),
            ).items():
                v = diff[ids]
                rows.append(
                    dict(
                        scope="pulse_" + name,
                        split="raw",
                        endpoint=channel,
                        method=test,
                        n=len(ids),
                        events=(v > 0).sum(),
                        opposite=(v < 0).sum(),
                        dead=(y["death"][ids] <= 112).sum(),
                        **ci(v),
                    )
                )


def alerts(d, t, y, z, masks, out, rows):
    forms = out["strict"]
    r = t["r"]
    n = len(r)
    for scope in ("all", "team"):
        use = masks[scope]
        for j, key in enumerate(("any", "half", "second")):
            for model in ("post", "counts"):
                p = forms[model]["p"][:, j]
                side = 1 + p[:, 1:].argmax(1)
                prob = p[np.arange(n), side]
                truth = z[key][np.arange(n), side] > 0
                for cut in (0.04, 0.08, 0.15):
                    ix = first(r, t["clock"], prob, use & (prob >= cut))
                    if len(ix) < 10:
                        continue
                    hit = truth[ix]
                    yes = ix[hit]
                    rows.append(
                        dict(
                            scope="call_" + scope,
                            endpoint=key,
                            split="strict",
                            method=model,
                            n=len(ix),
                            events=hit.sum(),
                            rate=hit.mean(),
                            pred=prob[ix].mean(),
                            cut=cut,
                            dead=(y["death"][yes] <= 112).sum(),
                            one=(y["hurt"][yes] >= 64).sum(),
                            wrong=((y["label"][ix] >= 0) & ~hit).sum(),
                            same_source=y["source"][yes, :, y["who"][yes], side[yes]].any(1).sum(),
                            lead=np.median(y["hurt"][yes]) / 64 if len(yes) else np.nan,
                            **bootstrap(d, r[ix])(hit - prob[ix]),
                        )
                    )
                    if model == "post" and key == "any" and scope == "team" and cut == 0.04:
                        same = y["source"][ix, :, y["who"][ix], side[ix]].any(1) & hit
                        for condition in [same & (y["hurt"][ix] >= 64), hit & (y["hurt"][ix] >= 64), hit, ~hit]:
                            q = ix[condition]
                            if not len(q):
                                continue
                            a = q[prob[q].argmax()]
                            game = d.iloc[t["r"][a]]
                            print(
                                "Case",
                                game.pair,
                                game["map"],
                                game["round"],
                                t["clock"][a],
                                t["i"][a] + 1,
                                side[a],
                                prob[a],
                                t["post"][a].any(1),
                                "previous",
                                t["pre"][a].any(1),
                                "turn",
                                t["turn"][a],
                                "yaw",
                                t["now"][a, t["i"][a], 3],
                                y["later"][a, t["i"][a], 3],
                                "fire",
                                y["fire"][a],
                                "attacker",
                                y["who"][a] + 1,
                                y["source"][a, :, :, side[a]].nonzero(),
                                y["label"][a],
                                y["hurt"][a],
                                y["deal"][a],
                                y["death"][a],
                                y["win"][a],
                                flush=True,
                            )


def main():
    d, t, y = prep()
    x, masks = columns(t)
    z = labels(t, y)
    out = fit(d, t, y, x, z)
    rows = []
    compare(d, t, y, z, masks, out, rows)
    movement(d, t, y, z, masks, rows)
    alerts(d, t, y, z, masks, out, rows)
    attribution(d, t, y, masks, out, rows)
    pd.DataFrame(rows).to_csv(OUT / "allaniteview.csv", index=False, float_format="%.8f")


def attribution(d, t, y, masks, out, rows):
    """Retrospective audits only. Never condition calls on emitter match or future HP."""
    n = len(t["r"])
    a = np.arange(n)
    now = t["now"][a, t["i"]]
    after = y["later"][a, t["i"]]
    delta = (after[:, 3] - now[:, 3] + 180) % 360 - 180
    # Single lateral side across all updated signals. Other sectors may co-occur.
    active = t["post"].any((1, 2))
    sign = active[:, 1].astype(int) - active[:, 3]
    side = np.where(sign == 1, 1, 3)
    turns = (after[:, 5] > 0) & (delta * sign >= 12) & (delta * sign <= 150)
    matched = y["label"] == side
    identified = y["source"][a, :, y["who"], side].any(1) & matched
    preactive = t["pre"].any((1, 2))
    eligible = masks["team"] & (sign != 0)
    events = dict(
        from_sector=matched,
        source=identified,
        source_early=identified & (y["hurt"] >= 64),
        outgoing=y["deal"] < y["hurt"],
        fall=y["death"] <= 112,
        active_turn=turns & (y["hurt"] > 32),
        first_shot=(y["fire"] < y["hurt"]) & (y["fire"] <= 112),
        victory=y["win"],
    )
    # +32 from forecast update: live through observation with no intervening exchange.
    clean = (after[:, 5] > 0) & (y["deal"] > 32) & (y["hurt"] > 32)
    for scope, use in dict(
        lateral=eligible,
        new_side=eligible & ~preactive[:, 1] & ~preactive[:, 3],
        at32_turn=eligible & clean & turns,
        at32_other=eligible & clean & ~turns,
    ).items():
        ci = bootstrap(d, t["r"][use])
        for key, val in events.items():
            rows.append(
                dict(
                    scope=scope,
                    split="raw",
                    endpoint=key,
                    method="frequency",
                    n=use.sum(),
                    events=val[use].sum(),
                    **ci(val[use]),
                )
            )
    # Estimate accuracy of side labels only where harm occurred. Not an alert metric.
    for scope, use in dict(team=masks["team"], lateral=eligible).items():
        use = use & (y["label"] >= 0)
        ci = bootstrap(d, t["r"][use])
        for split, forms in out.items():
            ok = {k: v["conditional"][use].argmax(1) == y["label"][use] for k, v in forms.items()}
            for ref in ("counts", "donor"):
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        endpoint="observed_harm",
                        method="accurate",
                        ref=ref,
                        n=use.sum(),
                        events=ok["post"].sum(),
                        rate=ok["post"].mean(),
                        base=ok[ref].mean(),
                        **ci(ok["post"].astype(int) - ok[ref]),
                    )
                )


if __name__ == "__main__":
    main()
