"""Ferberite. Can motion through a gun kill beat pre-kill extrapolation?

Development only. Extend Maghemite Reset on all Aragonite preplant
wound +2s readings with the same underlying team/event/map, team/event
and map exclusion refits. No reserve data. Exploratory screening included
hundreds of correlated actor, trajectory, orientation, timing and weight
variants on these same labels. Paired fixed-forecast series intervals omit
selection and refit uncertainty. Readings can overlap. First keeps the
earliest eligible reading per round within each subset. Equal gives each
round unit total weight. Omit excludes one map without further refitting.

Use each live player's last opposing gun kill if 16 to 128 ticks old
inclusive and a teammate survives. As in Reset, drop two incomplete
movement histories, plus skip one killer with missing earlier poses.
Use the first quarter-second grid pose on or after the kill as origin
and the current reading as endpoint. Estimate incoming velocity from the
half-second ending at the last grid pose strictly before the kill, using
one quarter instead when the kill is exactly two seconds old. The
pre- and post-kill intervals do not overlap. All positions are horizontal.
Both the surviving roster and site weights are known at the reading.

Course adds a sum of corrections to Reset T log odds. For each living
player, take effective speed before minus after the kill, measured by
net displacement per second divided by 220, clipped to [0,1.2]. Weight
by .15. This conflates braking and changes of direction. Add .5 times
the decrease in mean distance to current surviving rivals frozen at
their post-kill origins, divided by 220, clipped to [0,2] and multiplied
by the player's Hausmannite site weight. Sum as a penalty for the
killer's team including the killer, credit .6 of the opponents' sum,
and deduct .2 if the killer has positive recorded flash duration at
the origin. Reverse the sign for a CT killer. Sum across eligible killers.

Linear keeps the flash flag but replaces both motion terms by projected
approach using the incoming velocity from the same origins. Past also
projects the origins from pre-kill observations. These straight-line
baselines ignore walls. Rush_pre retains the actual speed change.
Wrong_pre and Wrong_post cycle pre-kill speed or post-kill speed and
approach among living teammates. Wrong_flash borrows an ally's flag.
Slow_path uses path length from quarter-second samples. Slow_turn uses
extra path length over net displacement. Wound anchors motion to the
original injury, holding killer and flash fixed. For up to one second
of elapsed time, Before swaps in the approach from an equally long
pre-kill interval. Balanced uses its incoming speed. Matched_projection
uses its projected approach without braking. Leave the Course term
unchanged if a matched control lacks a needed pose.

Episode keeps the first eligible reading per round, latest qualifying
killer and kill tick, breaking ties by lowest slot. First_paired also
requires a single such killer and age up to one second. Episode_early
excludes any qualifying kill at the original wound tick. Episode_clear
excludes any positive flash flag for the qualifying killers. Blocked
requires no sampled open rival ray now or a quarter-second ago.

For mortality add each person's largest risk contribution across these
kills to Braunite First five-second death log odds. Sum Brier across
ten players. Advantage separately tilts the held five-second loss count
law by exp(increment times sign of CT minus T losses). Score three
classes by summed Brier. Neither transfer enters Course. Shift scores
one first qualifying change per round and threshold, oriented toward
the side gaining probability. Switch requires the favorite to change,
favorite requires the gaining side to end favored. Lead is the median
time to the next unambiguous opposing gun kill within two seconds where
present. Traded counts a return kill on that attacker within 1.5 seconds.
Ahead and behind mean fewer or more losses in five seconds. Subsequent
observations only serve as labels. Use BRAUNITE_CACHE for the existing
local forecasts. Spectator information and demo cues do not establish
perception, intent, causation or the benefit of a proposed action.
"""

import time

import numpy as np
import pandas as pd
from maghemitevalue16 import (
    BITS,
    IDS,
    OUT,
    PRIOR,
    SIGN,
    STAGE,
    assess,
    bank,
    build,
    development,
    equal,
    gather,
    labels,
    lanes,
    moments,
    norm,
    perturb,
    rotate,
    sample,
    signals,
)
from ramsdellitevalue16 import align

FILE = OUT / "ferberitevalue.csv"


def frames(z, r, lead):
    with np.load(OUT / "refugegrid-local.npz") as f:
        off = f["off"]
        wanted = 128 - lead
        assert wanted.max() <= 128
        take = np.searchsorted(off, wanted)
        np.testing.assert_array_equal(off[take], wanted)
        rows = f["x"][z["ix"][r, None], take].astype(float)
    np.testing.assert_array_equal(rows[:, 0], z["x"][r, 0])
    return rows


def courses(z, data):
    r, j, h, age, ally, enemy, net, near, far, quiet, outward, stranded = data
    live = z["live"][r]
    n = len(live)
    i = np.arange(10)
    a = np.arange(n)
    leader = j[:, None] == i
    own = ally | leader
    # Use the latest quarter-second boundary strictly BEFORE the kill
    # for pre-course, the earliest on or AFTER the kill for observed motion.
    pre = age // 16 + 1
    # 48 ticks before the wound is absent. At a kill exactly two seconds
    # old, the pre-course instead uses the prior sixteen ticks.
    width = np.where(pre == 9, 1, 2)
    lead = 16 * np.stack(
        [h * 0, h, pre, pre + width, pre + 1, h.clip(max=2), (pre + h).clip(max=9), h * 0 + 8, h * 0 + 9, h * 0 + 10], 1
    )
    assert ((lead[:, 1] <= age) & (lead[:, 2] > age)).all()
    x = frames(z, r, lead)
    valid = ~((x[:, :6, :, 5] <= 0) & live[:, None]).any((1, 2))
    extra = ~((x[:, 6:, :, 5] <= 0) & live[:, None]).any((1, 2))
    now, initial, before, old, quarter, last, matched, wound, wbefore, wolder = x[:, :, :, :2].transpose(1, 0, 2, 3)
    delta = now - initial
    v = (before - old) / width[:, None, None]
    speed = norm(v) / 55
    extrap = v * h[:, None, None]
    velocity = delta / h[:, None, None]
    final = norm(velocity) / 55
    active = norm(now - last) / (55 * h.clip(max=2)[:, None])
    start = norm(before - quarter) / 55
    # Freeze all live rivals at the first eligible pose for every player.
    other = live[:, None] & (i[:, None] // 5 != i // 5)

    def dist(t, b=initial):
        return (norm(t[:, :, None] - b[:, None]) * other).sum(2) / other.sum(2) / 220

    expected = initial + extrap
    projected = dist(expected) - dist(initial)
    actual = dist(now) - dist(initial)
    np.testing.assert_allclose(actual[ally], net[ally], atol=1e-7)
    # Penalize lost speed and rushing toward the surviving opponents.
    lost = (speed - final).clip(0, 1.2)
    close = (-actual).clip(0, 2)
    close_v = (-projected).clip(0, 2)
    flash = x[a, 1, j, 14] > 0
    damage = x[:, 2, :, 5] > x[:, 0, :, 5]
    shots = z["activity"][r, :, 0] < age[:, None]
    hit = z["activity"][r, :, 1] < age[:, None]

    def pooled(v, group=ally):
        return (v * group).sum(1)

    def apply(k, v):
        vals[k] = np.bincount(r, weights=v * valid * SIGN[j], minlength=len(z["r"]))

    past, _ = align(z)
    post = norm(np.diff(past[r], axis=1)) / 55
    route = (post * (np.arange(8)[None, :, None] < h[:, None, None])).sum(1) / h[:, None]
    path0 = (norm(before - quarter) + norm(quarter - old)) / (55 * width[:, None])
    assert ((route >= final - 1e-6) & (path0 >= speed - 1e-6)).all()
    still = (path0 - route).clip(0, 1.2)
    change = ((route - final) - (path0 - speed)).clip(0, 1.2)
    fast = (final - speed).clip(0, 1.2)
    vals = {}

    def total(loss=lost, press=close, lead_flash=flash, ratio=0.6, ml=0.15, mp=0.5, mf=0.2, weight=near):
        penalty = ml * loss + mp * press * weight
        return -pooled(penalty, own) - mf * lead_flash + ratio * pooled(penalty, enemy)

    course = total()
    apply("course", course)
    for key, ratio in [("all", 1), ("none", 0), ("three_quarters", 0.75), ("half", 0.5)]:
        apply("role_" + key, total(ratio=ratio))
    for key, loss in dict(
        path=still,
        turn=change,
        mild=(lost - 0.25 * fast),
        mid=(lost - 0.5 * fast),
        signed=(lost - fast),
        extra=lost + 0.5 * still,
        pre=0.4 * speed,
        post=0.4 * (1 - final.clip(0, 1)),
        wide=lost * 1.3,
        no=lost * 0,
        short=(start - active).clip(0, 1.2),
        shot=lost * (~shots | leader),
        hurt=lost * ~damage,
        quiet=lost * (quiet | leader),
        hit=lost * ~hit,
    ).items():
        apply("slow_" + key, total(loss))
    for key, press in dict(
        pre=close_v,
        diff=(close - close_v).clip(0, 2),
        full=close - close_v,
        extra=close + 0.25 * close_v,
        no=0.0,
        boost=1.4 * close,
        down=0.65 * close,
        flip=actual.clip(0, 2),
    ).items():
        apply("rush_" + key, total(press=press))
    apply("flash_none", total(mf=0))
    apply("flash_boost", total(mf=0.3))
    apply("flash_quarter", total(lead_flash=x[a, 2, j, 14] > 0))
    apply("flash_now", total(lead_flash=x[a, 0, j, 14] > 0))
    apply("flash_scaled", total(lead_flash=x[a, 1, j, 14].clip(0, 1)))
    apply("half", course * 0.5)
    apply("double", course * 2.0)
    apply("reverse", -course)
    apply("no_role", total(ratio=1, mf=0))
    apply("wrong_site", total(weight=far))
    apply("no_site", total(weight=0.2))
    apply("killer", total(lost * leader, close * leader))
    apply("others", total(lost * ~leader, close * ~leader))
    apply("clock", np.full_like(course, -0.07))
    apply("flash_only", total(mp=0, ml=0))
    apply("brake_only", total(mp=0, mf=0))
    apply("rush_only", total(ml=0, mf=0))
    apply("ct", course * (j >= 5))
    apply("t", course * (j < 5))
    apply("unique", course / np.bincount(r, minlength=len(z["r"]))[r])
    # Same cohort, swap the pre-kill velocity vector within the living side.
    peer = rotate(live)
    swapped = peer[a, j]

    def rotate_field(f):
        return f[a[:, None], peer]

    def closing(v):
        return (dist(initial) - dist(initial + v * h[:, None, None])).clip(0, 2)

    alt = (rotate_field(speed) - final).clip(0, 1.2)
    backward = closing(-v)
    apply("wrong_pre", total(loss=alt))
    apply("wrong_all", total(alt, closing(rotate_field(v)), x[a, 1, swapped, 14] > 0))
    apply("wrong_post", total((speed - rotate_field(final)).clip(0, 1.2), rotate_field(close)))
    apply("wrong_flash", total(lead_flash=x[a, 1, swapped, 14] > 0))
    apply("wrong_course", total(press=closing(rotate_field(v))))
    apply("backward", total(press=backward))
    apply("linear", total(ml=0, press=close_v))
    # Start the free projection from the last strictly pre-kill observation.
    fly = before + v
    across = (dist(fly, fly) - dist(fly + extrap, fly)).clip(0, 2)
    apply("past", total(ml=0, press=across))
    apply("depart", total(press=(projected - actual).clip(0, 2)))
    apply("lagged", total(press=closing(before - quarter)))
    # Full quarter speed changes versus net displacement over the whole interval.
    apply("transient", total(loss=(start - post[a, h - 1]).clip(0, 1.2)))
    apply("immediate", total(loss=(speed - post[a, h - 1]).clip(0, 1.2)))
    apply("terminal", total(loss=(speed - post[:, 0]).clip(0, 1.2)))
    apply("path_turn", total(loss=still + change))
    # A wound-anchored placebo is available even when that initial
    # damage did not produce the current kill. Keep killer role and flash.
    wloss = ((norm(wbefore - wolder) - norm(now - wound) / 8) / 55).clip(0, 1.2)
    wclose = (dist(wound, wound) - dist(now, wound)).clip(0, 2)
    apply("wound", np.where(extra, total(wloss, wclose), course))
    use = extra & (pre + h <= 9)
    # Duration-matched controls end strictly before the kill.
    same = norm(before - matched) / (55 * h[:, None])
    oldclose = (dist(matched, matched) - dist(before, matched)).clip(0, 2)
    apply("before", np.where(use, total(press=oldclose), course))
    apply("balanced", np.where(use, total((same - final).clip(0, 1.2)), course))
    apply(
        "matched_projection", np.where(use, total(ml=0, press=closing((before - matched) / h[:, None, None])), course)
    )
    # Per-person effects for the five-second direct transfer check.
    what = dict(
        course=0.15 * lost + 0.5 * close * near + 0.2 * flash[:, None] * leader,
        linear=0.5 * close_v * near + 0.2 * flash[:, None] * leader,
        brake=0.15 * lost,
        close=0.5 * close * near,
        flash=0.2 * flash[:, None] * leader,
    )
    fields = {}
    for k, b in what.items():
        f = np.zeros_like(z["live"], float)
        np.maximum.at(f, r, b * (own + 0.6 * enemy) * valid[:, None])
        fields[k] = f
    assert valid.sum() == len(valid) - 1
    details = (r, j, h, age, valid, flash, speed, final, near, close, close_v, lost, course)
    return vals, fields, details


def advantage(rows, z, frame, s, idx, delta, fields):
    raw = gather(STAGE, z, s)["first"]
    risk = raw[:, 36:46]
    death = dict(original=risk)
    for k, v in dict(**fields, reverse=-fields["course"], half=0.5 * fields["course"]).items():
        death[k] = risk / (risk + (1 - risk) * np.exp(-v))
    assess(rows, z, frame, s, "mortality", BITS[idx], death, ["course"])
    q = raw[:, :36]
    count = np.arange(36)
    direction = np.sign(count % 6 - count // 6)
    column = np.eye(3)[1 + direction]
    pred = {"original": q @ column}
    for name in ("course", "linear", "wrong_pre", "half", "reverse", "flash_only", "brake_only", "rush_only"):
        tilt = q * np.exp(delta[name][:, None] * direction)
        tilt /= tilt.sum(1, keepdims=True)
        pred[name] = tilt @ column
    assess(rows, z, frame, s, "advantage", column[IDS[idx]], pred, ["course"])
    return pred["original"]


def examples(rows, z, frame, pred, data, idx, law):
    old = pred["reset"]
    q = pred["course"]
    r, j, h, age, valid, flash, speed, final, near, close, projected, lost, course = data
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
                model="course",
                ref="reset",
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
                ids = ix[(hit == yes) & (up == lead) & (np.bincount(r, minlength=len(y))[ix] == 1)]
                if not len(ids):
                    continue
                u = ids[np.argmax(abs(q[ids] - old[ids]))]
                a = frame.iloc[u]
                b = np.flatnonzero(r == u)[0]
                live = np.flatnonzero(z["live"][u])
                print(
                    "case",
                    a.pair,
                    a["map"],
                    a["round"],
                    z["tick"][u],
                    "Reset",
                    old[u],
                    "Course",
                    q[u],
                    "T win",
                    y[u],
                    "live",
                    live,
                    "killer",
                    j[b],
                    "age",
                    age[b],
                    "flash",
                    flash[b],
                    "seconds",
                    h[b] / 4,
                    "start speed",
                    (220 * speed[b, live]).round(),
                    "end speed",
                    (220 * final[b, live]).round(),
                    "projected",
                    (220 * projected[b, live]).round(),
                    "actual",
                    (220 * close[b, live]).round(),
                    "site",
                    near[b, live].round(3),
                    "first",
                    z["src"][u],
                    z["dst"][u],
                    z["kill_lag"][u],
                    z["trade"][u],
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
    vals, fields, test = courses(z, data)
    r, j, h, age, valid, flash, *_ = test
    print("features", round(time.monotonic() - start, 1), len(vals), valid.mean())
    idx, _ = labels(z)
    rows = []
    flagged = np.bincount(r, weights=flash, minlength=len(y)) > 0
    episode = masks["episode"]
    masks.update(
        episode_early=episode & (np.bincount(r, weights=(age == 128), minlength=len(y)) == 0),
        episode_flash=episode & flagged,
        episode_clear=episode & ~flagged,
        episode_late=episode & (np.bincount(r, weights=(age == 128), minlength=len(y)) > 0),
    )
    for s in ("strict", "teams", "maps"):
        pair = gather(PRIOR, z, s)["pair"]
        guard = perturb(pair, opts["guard"])
        split = perturb(guard, old["split"])
        base = perturb(split, reset["reset"])
        if s == "strict":
            np.testing.assert_allclose(np.mean((y - base) ** 2), 0.1263666365, atol=1e-9, rtol=0)
        pred = {k: perturb(base, v) for k, v in vals.items()}
        pred.update(
            reset=base,
            split=split,
            guard=guard,
            no_reset=perturb(split, vals["course"]),
            no_stranded=perturb(split, reset["outward"] + vals["course"]),
            no_outward=perturb(split, reset["stranded"] + vals["course"]),
            no_split=perturb(guard, reset["reset"] + vals["course"]),
        )
        assert not vals["course"][~masks["support"]].any()
        assess(rows, z, frame, s, "win", y, pred, ["course"])
        equal(rows, z, frame, s, pred, "course")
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
                    {k: pred[k][m] for k in ["course", "reset", "linear"]},
                    ["course"],
                )
        for task, mask in masks.items():
            keys = [
                "course",
                "reset",
                "linear",
                "rush_pre",
                "wrong_pre",
                "slow_path",
                "wrong_flash",
                "wrong_post",
                "role_none",
                "no_role",
                "no_reset",
                "wound",
            ]
            if task in ("paired", "first_paired"):
                keys += ["before", "balanced", "matched_projection"]
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                task,
                y[mask],
                {k: pred[k][mask] for k in keys},
                ["course"],
            )
        law = advantage(rows, z, frame, s, idx, vals, fields)
        if s == "strict":
            examples(rows, z, frame, pred, test, idx, law)
        print(
            s, round(time.monotonic() - start, 1), {k: round(float(((p - y) ** 2).mean()), 7) for k, p in pred.items()}
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
