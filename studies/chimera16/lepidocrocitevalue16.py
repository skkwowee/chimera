"""Lepidocrocite. Compare motion around opposing gun injuries.

Development only. Extend Akaganeite Brace on the same preplant pauses
two seconds after Aragonite gun damage. Retain the underlying refits
excluding teams, event and map, teams and event, or map only. First
selects the earliest eligible pause per round in each slice. Equal
weights each round once. Omit drops one map without further refitting.
Pauses overlap. Screening hundreds of correlated roles, movements,
times and coefficients on these labels guided selection. Paired
series intervals hold forecasts fixed, excluding refit and selection
uncertainty. Use BRAUNITE_CACHE for the local forecasts.

At each pause include the original injury and, for each player alive
then, their latest opposing gun injury if 16 to 127 ticks old. For
simultaneous sources use the lowest slot. The latter injuries can
share a victim or a burst with the original. Skip four event readings
missing needed poses. All terms apply only to players alive at the
pause. For each event use a pre interval of sixteen ticks ending at
the last quarter boundary strictly before the injury and a post
interval of sixteen ticks beginning at the next boundary. The latter
can start on the injury tick. Fix all bearings at the pre interval
end. On the victim side use the bearing to the shooter. On the
shooter side use the bearing to the victim. Use horizontal motion.
No claim any participant knew the opposing player's location.

Relay shifts T log odds by summing T minus CT over events and players.
Fire credits .065 if no recorded gunshot in ticks 1 to 16 before
injury. Subtract .15 for a firing teammate of the victim, excluding
the victim. Look credits .08 times the positive increase in yaw cosine
to the fixed bearing from the end of the pre interval to the end of
the post interval. Curve credits .12 times the pre turn. Use half
of one minus direction cosine from the preceding movement segment
to the pre segment, times pre speed. The preceding segment lasts
sixteen ticks, or thirty-two for the original injury. A stationary
vector has cosine zero. Back subtracts 1.5 times the victim's positive
post velocity component away from the shooter times Hausmannite
site weight. Normalize speed by 220 units per second capped at 1.2.

Before and After both keep Fire. Compare yaw change and victim motion
within the matching pre or post interval, and turns into that interval.
The turn into the post interval uses the last full pre interval for
reference. Raw omits Fire. Shot_later uses ticks 1 to 16 after injury.
Wrong and Swapped controls cycle the specified variable among living
teammates. Fresh excludes tied sources and victims with another opposing
gun injury in the previous 32 ticks. Once averages instead of summing
event terms. Starter has no valid later injury, Followup has at least
one and New_hit requires a fresh later injury. Repeat keeps the union
of first eligible readings per distinct later victim injury. Episode
and Paired are Akaganeite's Episode and First_paired. Even requires
equal survivor counts. Covered requires no sampled open rival rays at
the pause or a quarter second earlier.

Mortality subtracts each slot's contribution from Braunite First
five-second death log odds. Advantage tilts the held loss counts by
exp(increment times sign of CT minus T losses), scoring summed Brier
over three classes. Neither enters Relay. Shift takes the first
qualifying move per round toward the side gaining probability. Switch
requires a change in favorite. Lead uses the first unique opposing
gun kill in two seconds where present, traded if returned in 1.5
seconds. Ahead and behind mean fewer and more losses in five seconds.
Subsequent events only supply labels. These spectator associations
cannot establish perception, individual intent or causal effects.
"""

import time

import numpy as np
import pandas as pd
from akaganeitevalue16 import (
    IDS,
    OUT,
    PRIOR,
    SIGN,
    STAGE,
    assess,
    bank,
    build,
    courses,
    development,
    equal,
    frames,
    gather,
    history,
    labels,
    lanes,
    moments,
    moves,
    norm,
    perturb,
    rotate,
    sample,
    signals,
    unit,
)
from aragonitebank16 import window
from braunitebridge16 import reserves
from braunitescore16 import BITS

FILE = OUT / "lepidocrocitevalue.csv"


def events(z):
    d, _ = history(z)
    lag = d.min(1)
    src = d.argmin(1)
    r, v = np.nonzero(z["live"] & (lag >= 16) & (lag < 128))
    j = src[r, v]
    dt = lag[r, v]
    r = np.r_[r, np.arange(len(z["r"]))]
    v = np.r_[v, z["j"]]
    j = np.r_[j, z["i"]]
    dt = np.r_[dt, np.full(len(z["r"]), 128)]
    h = dt // 16
    lead = np.stack([h * 0, h + 3 + (h == 8), h + 2, h + 1, h, h - 1], 1) * 16
    assert ((lead[:, 3] > dt) & (lead[:, 4] <= dt) & (lead[:, 5] >= 0)).all()
    x = frames(z, r, lead)
    n = len(r)
    a = np.arange(n)
    i = np.arange(10)
    live = z["live"][r]
    valid = ~((x[:, :, :, 5] <= 0) & live[:, None]).any((1, 2))
    valid &= (x[a, 3, j, 5] > 0) & (x[a, 3, v, 5] > 0)
    actor = (i == v[:, None]) & live
    sender = i == j[:, None]
    own = live & (i // 5 == v[:, None] // 5)
    ally = own & ~actor
    other = live & ~own
    rival = other & ~sender
    now, o1, o2, o3, o4, o5 = x[:, :, :, :2].transpose(1, 0, 2, 3)
    old = (o2 - o1) / (1.0 + (h == 8))[:, None, None]
    pre = o3 - o2
    post = o5 - o4
    tail = now - o4
    last = tail / h[:, None, None]
    source = o3[a, j, None]
    target = o3[a, v, None]
    opposite = np.where(own[:, :, None], source, target)
    relative = opposite - o3

    def cos(x, y):
        return (unit(x) * unit(y)).sum(2).clip(-1, 1)

    def speed(x):
        return (norm(x) / 55).clip(0, 1.2)

    def pivot(x, y):
        return 0.5 * (1 - cos(x, y)) * speed(y)

    def transfer(x, v=relative):
        return cos(x, v) * speed(x)

    def yaw(k):
        theta = np.deg2rad(x[:, k, :, 3])
        return np.stack([np.cos(theta), np.sin(theta)], 2)

    first = pivot(old, pre)
    second = pivot(pre, post)
    look = cos(yaw(3), relative)
    gaze = cos(yaw(5), relative)
    post_turn = pivot(old, post)
    fire_before = (x[:, 3, :, 8] < x[:, 2, :, 8]) & (x[:, 3, :, 7] == x[:, 2, :, 7])
    _, _, dist, p = reserves(z)
    near = (np.exp(-dist / 1100) * abs(2 * p - 1)[:, None])[r]
    with np.load(OUT / "popfire-local.npz") as f:
        hit_clock = z["tick"][r] - dt
        row, e = window(f["events"], z["r"][r], hit_clock - 65, 81)
    age = hit_clock[row] - e[:, 1]
    gun = (e[:, 2] >= 0) & (e[:, 4] == 1) & (e[:, 5] == 2)

    def flag(use):
        keep = gun & use
        out = np.zeros_like(live)
        out[row[keep], e[keep, 2]] = True
        return out

    # Flag a second wound of the same victim within half a second,
    # including bullets from another shooter. Never inspect beyond the pause.
    injured = (
        (e[:, 2] >= 0)
        & (e[:, 4] == 1)
        & (e[:, 5] == 0)
        & (e[:, 6] > 0)
        & (e[:, 3] == v[row])
        & (e[:, 2] // 5 != v[row] // 5)
    )
    same = np.bincount(row[injured & (age == 0)], minlength=n)
    assert (same >= 1).all()
    previous = np.bincount(row[injured & (age >= 1) & (age <= 32)], minlength=n) > 0
    fresh = ~previous & (same == 1)
    assert (e[:, 1] <= z["tick"][r[row]]).all()
    assert valid.sum() == 19127
    anchor = dt == 128
    ago = lead[:, 3] - dt
    fired = flag((age >= ago[row]) & (age < ago[row] + 16))
    tap = flag((age >= 1) & (age <= 16))
    spent = flag((age >= 17) & (age <= 32))
    earlier = flag((age >= 33) & (age <= 48))
    later = flag((age < 0) & (age >= -16))
    amp = (gaze - look).clip(0, 2)
    fix = (gaze - cos(yaw(4), relative)).clip(0, 2)
    prior = (look - cos(yaw(2), relative)).clip(0, 2)
    back = (-transfer(post)).clip(0, 1.2)

    preback = (-transfer(pre)).clip(0, 1.2)
    late = (-transfer(last)).clip(0, 1.2)
    alt = (1 - p[:, None]) * z["dist"][:, 0, 0] + p[:, None] * z["dist"][:, 0, 1]
    far = (np.exp(-alt / 1100) * abs(2 * p - 1)[:, None])[r]
    l = len(z["r"])
    vals = {}

    def signed(w):
        return np.bincount(r, weights=(w @ SIGN) * valid, minlength=l)

    count = np.bincount(r, weights=valid, minlength=l)

    def firing(shot):
        return 0.065 * (~shot) * live - 0.15 * shot * ally

    activity = firing(tap)
    yaw_score = 0.08 * amp * live
    recoil = -1.5 * back * near * actor
    curve = 0.12 * first * live
    score = activity + yaw_score + recoil + curve
    vals["relay"] = signed(score)
    # Term ablations and quarter-second replacements.
    for key, term in dict(
        fire=activity,
        look=yaw_score,
        back=recoil,
        curve=curve,
        ready=0.065 * (~tap) * live,
        ally=-0.15 * tap * ally,
        motion=curve + recoil,
        response=yaw_score + recoil,
        pre=activity + curve,
    ).items():
        vals[key + "_only"] = signed(term)
        vals["drop_" + key] = signed(score - term)
    for key, b in dict(
        tap=tap,
        spent=spent,
        early=earlier,
        later=later,
        aligned=fired,
        magazine=fire_before,
        burst=tap & later,
        always=np.ones_like(tap),
        never=np.zeros_like(tap),
    ).items():
        if key != "tap":
            vals["shot_" + key] = signed(score - activity + firing(b))
    peer = rotate(live)

    def borrowed(t):
        return t[a[:, None], peer]

    vals["shot_wrong"] = signed(score - activity + firing(borrowed(tap)))
    vals["shot_swapped"] = signed(score + 0.15 * tap * ally - 0.15 * tap * rival)
    vals["live_only"] = signed(0.065 * live)
    # Compare survivor turns toward their opposing participant's
    # pre-injury position, keeping the goal bearing fixed at all poses.
    away = (look - gaze).clip(0, 2)
    thru = (cos(yaw(4), relative) - look).clip(0, 2)
    mid = (1 - cos(yaw(5), yaw(3))) * 0.5
    friend = np.where(own[:, :, None], target, source) - o3
    true_friend = (cos(yaw(5), friend) - cos(yaw(3), friend)).clip(0, 2)
    wrong_side = (cos(borrowed(yaw(5)), relative) - cos(borrowed(yaw(3)), relative)).clip(0, 2)
    for key, b in dict(
        after=fix,
        before=prior,
        cross=thru,
        away=away,
        any=mid,
        wrong=wrong_side,
        friend=true_friend,
        source=amp * other,
        target=amp * own,
        approach=(transfer(post) - transfer(pre)).clip(0, 2),
        only=amp * (ally | rival),
    ).items():
        vals["yaw_" + key] = signed(score - yaw_score + 0.08 * b * live)
    for key, b in dict(
        after=second,
        common=post_turn,
        boost=first * 2,
        differ=(second - first).clip(-1, 1),
        early=first * (h[:, None] >= 4),
        steady=speed(pre),
        accel=(speed(post) - speed(pre)).clip(0),
        brake=(speed(pre) - speed(post)).clip(0),
    ).items():
        vals["curve_" + key] = signed(score - curve + 0.12 * b * live)
    for key, b in dict(
        before=preback,
        late=late,
        swapped=borrowed(back),
        reverse=transfer(post).clip(0),
        plain=0.25 * speed(post),
        raw=0.15 * back / near.clip(0.01),
        incremental=(back - preback).clip(0),
        cap=np.minimum(back, 0.25),
    ).items():
        vals["step_" + key] = signed(score - recoil - 1.5 * b * near * actor)
    vals["step_site"] = signed(score - recoil - 1.5 * back * far * actor)
    prior_move = 0.08 * prior * live - 1.5 * preback * near * actor + 0.12 * first * live
    after_move = 0.08 * fix * live + recoil + 0.12 * second * live
    vals.update(
        before=signed(activity + prior_move),
        after=signed(activity + after_move),
        during=signed(activity + 0.08 * thru * live + recoil + curve),
        before_raw=signed(prior_move),
        after_raw=signed(after_move),
        no_roles=signed(0.065 * (~tap) * live + curve + 0.08 * mid * live),
        first_injury=signed(score * anchor[:, None]),
        follow=signed(score * ~anchor[:, None]),
        dead=signed(score * ~live[a, v, None]),
        survivor=signed(score * live[a, v, None]),
        once=signed(score / count[r, None].clip(1)),
        half=0.5 * vals["relay"],
        boost=1.5 * vals["relay"],
        reverse=-vals["relay"],
    )
    vals.update(
        fresh=signed(score * fresh[:, None]),
        burst=signed(score * ~fresh[:, None]),
        strict_pair=signed(score * (same == 1)[:, None]),
        fresh_before=signed((activity + prior_move) * fresh[:, None]),
        fresh_after=signed((activity + after_move) * fresh[:, None]),
    )
    assert np.isfinite(np.stack(list(vals.values()))).all()
    present = np.bincount(r, weights=valid * ~anchor, minlength=l) > 0
    alive = z["live"][np.arange(l), z["j"]]
    # First eligible reading per distinct follow-up victim and injury tick.
    ids = np.flatnonzero(valid & ~anchor)
    unique = np.column_stack([z["r"][r[ids]], v[ids], hit_clock[ids]])
    firstrow = np.zeros(l, bool)
    firstrow[r[ids[np.unique(unique, axis=0, return_index=True)[1]]]] = True
    clean = np.bincount(r, weights=valid * ~anchor * fresh, minlength=l) > 0
    masks = dict(
        starter=~present,
        followup=present,
        survive=alive,
        dead=~alive,
        new_hit=clean,
        repeated_only=present & ~clean,
        repeat=firstrow,
        multiple=count > 2,
        single=count == 2,
        even=z["live"][:, :5].sum(1) == z["live"][:, 5:].sum(1),
        covered=~z["seen"].any((1, 2, 3)),
    )
    risk = {}
    for key, b in dict(
        relay=score,
        before=activity + prior_move,
        after=activity + after_move,
        motion=curve + recoil,
        fire=activity,
        yaw=yaw_score,
    ).items():
        w = np.zeros_like(z["live"], float)
        np.add.at(w, r, b * valid[:, None])
        risk[key] = w
    info = (r, j, v, dt, valid, activity, curve, yaw_score, recoil, tap)
    print(
        "injury clocks",
        n,
        valid.sum(),
        "follow-up events",
        len(np.unique(unique, axis=0)),
        "masks",
        {k: int(m.sum()) for k, m in masks.items()},
    )
    return vals, risk, masks, info


def advantage(rows, z, frame, s, idx, delta, risk):
    raw = gather(STAGE, z, s)["first"]
    base = raw[:, 36:46]
    death = dict(original=base)
    for key, v in dict(**risk, reverse=-risk["relay"], half=0.5 * risk["relay"]).items():
        death[key] = base / (base + (1 - base) * np.exp(v))
    assess(rows, z, frame, s, "mortality", BITS[idx], death, ["relay"])
    q = raw[:, :36]
    count = np.arange(36)
    direction = np.sign(count % 6 - count // 6)
    column = np.eye(3)[1 + direction]
    pred = {"original": q @ column}
    for name in ("relay", "before", "after", "shot_wrong", "half", "reverse", "fire_only", "motion_only"):
        tilt = q * np.exp(delta[name][:, None] * direction)
        tilt /= tilt.sum(1, keepdims=True)
        pred[name] = tilt @ column
    assess(rows, z, frame, s, "advantage", column[IDS[idx]], pred, ["relay"])
    return pred["original"]


def examples(rows, z, frame, pred, data, idx, law):
    old = pred["brace"]
    q = pred["relay"]
    r, j, v, dt, valid, activity, curve, look, back, tap = data
    y = z["win"]
    adv = np.sign(IDS[idx] % 6 - IDS[idx] // 6)
    turned = (q >= 0.5) != (old >= 0.5)
    for task, cut in [("win", x) for x in (0.01, 0.025, 0.05, 0.075)] + [
        ("switch", 0.0),
        ("switch", 0.05),
        ("favorite", 0.025),
    ]:
        pick = abs(q - old) >= cut
        if task == "switch":
            pick &= turned
        if task == "favorite":
            pick &= (q > 0.5) == (q > old)
        keep = np.flatnonzero(pick)
        ix = keep[np.unique(z["r"][keep], return_index=True)[1]]
        if not len(ix):
            continue
        up = q[ix] > old[ix]
        hit = up == y[ix]
        price = np.where(up, q[ix], 1 - q[ix])
        prior = np.where(up, old[ix], 1 - old[ix])
        good = adv[ix] * np.where(up, 1, -1)
        lag = z["kill_lag"][ix]
        lead = lag <= 128
        rows.append(
            dict(
                split="strict",
                scope="shift",
                task=task,
                model="relay",
                ref="brace",
                cut=cut,
                n=len(ix),
                rounds=len(np.unique(z["r"])),
                hits=hit.sum(),
                miss=(~hit).sum(),
                next_kill=lead.sum(),
                traded=z["trade"][ix].sum(),
                lead_median=np.median(lag[lead]) / 64 if lead.any() else None,
                forecast=price.mean(),
                prior=prior.mean(),
                observed=hit.mean(),
                gain=((prior - hit) ** 2 - (price - hit) ** 2).mean(),
                ahead=(good > 0).sum(),
                behind=(good < 0).sum(),
                expected_ahead=law[ix, np.where(up, 2, 0)].sum(),
                expected_behind=law[ix, np.where(up, 0, 2)].sum(),
            )
        )
        if cut != 0.025 or task != "win":
            continue
        for yes in [True, False]:
            for lead in [True, False]:
                ids = ix[(hit == yes) & (up == lead)]
                if not len(ids):
                    continue
                u = ids[np.argmax(abs(q[ids] - old[ids]))]
                a = frame.iloc[u]
                print(
                    "case",
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][u],
                    "Brace",
                    old[u],
                    "Relay",
                    q[u],
                    "T win",
                    y[u],
                    "live",
                    np.flatnonzero(z["live"][u]),
                    "first",
                    z["src"][u],
                    z["dst"][u],
                    z["kill_lag"][u],
                    z["trade"][u],
                )
                for b in np.flatnonzero((r == u) & valid):
                    print(
                        "wound",
                        j[b],
                        v[b],
                        dt[b],
                        "shots",
                        np.flatnonzero(tap[b]),
                        "delta",
                        np.round([x[b] @ SIGN for x in (activity, curve, look, back)], 3),
                        "impact",
                        np.round(activity[b] + curve[b] + look[b] + back[b], 3),
                    )


def main():
    start = time.monotonic()
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    old, _, trace, missing = build(z)
    mesh = bank(z, frame)
    details = lanes(z, mesh)
    opts, _ = signals(z, mesh, details)
    y = z["win"]
    reset, masks, data, _ = moments(z, trace, missing)
    prev, _, details = courses(z, data)
    brace, info = moves(z, frame, data, details)
    vals, risk, extra, test = events(z)
    valid = test[4]
    masks = dict(episode=masks["episode"], paired=masks["first_paired"], **extra)
    rows = []
    idx, _ = labels(z)
    print("features", round(time.monotonic() - start, 1), len(vals), valid.mean())
    for s in ("strict", "teams", "maps"):
        pair = gather(PRIOR, z, s)["pair"]
        guard = perturb(pair, opts["guard"])
        split = perturb(guard, old["split"])
        prior = perturb(split, reset["reset"])
        course = perturb(prior, prev["course"])
        base = perturb(course, brace["brace"])
        if s == "strict":
            np.testing.assert_allclose(np.mean((y - base) ** 2), 0.1252969138, atol=1e-9, rtol=0)
        pred = {k: perturb(base, w) for k, w in vals.items()}
        pred.update(brace=base, course=course, no_brace=perturb(course, vals["relay"]))
        assess(rows, z, frame, s, "win", y, pred, ["relay"])
        equal(rows, z, frame, s, pred, "relay")
        timing = {k: pred[k] for k in ("before", "after", "before_raw", "after_raw", "brace", "relay", "fire_only")}
        assess(rows, z, frame, s, "quarter", y, timing, ["before", "after"])
        for task, mask in (("followup_turn", extra["followup"]), ("new_turn", extra["new_hit"])):
            keys = ["before", "after", "fresh_before", "fresh_after", "relay", "fresh", "brace"]
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                task,
                y[mask],
                {k: pred[k][mask] for k in keys},
                ["after", "fresh_after"],
            )
        if s == "strict":
            for name in sorted(frame["map"].unique()):
                m = frame["map"].to_numpy() != name
                assess(
                    rows,
                    dict(r=z["r"][m]),
                    frame.iloc[m],
                    s,
                    "omit_" + name,
                    y[m],
                    {k: pred[k][m] for k in ["relay", "brace"]},
                    ["relay"],
                )
        for task, mask in masks.items():
            keys = [
                "relay",
                "brace",
                "before",
                "after",
                "drop_curve",
                "drop_fire",
                "drop_back",
                "shot_wrong",
                "yaw_wrong",
                "step_swapped",
                "first_injury",
                "follow",
            ]
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                task,
                y[mask],
                {k: pred[k][mask] for k in keys},
                ["relay"],
            )
        law = advantage(rows, z, frame, s, idx, vals, risk)
        if s == "strict":
            examples(rows, z, frame, pred, test, idx, law)
        print(
            s, round(time.monotonic() - start, 1), {k: round(float(((p - y) ** 2).mean()), 7) for k, p in pred.items()}
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
