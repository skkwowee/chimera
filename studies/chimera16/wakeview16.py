"""Development landmark forecasts before and after teammate loss.

At a fresh preplant firearm injury to living j, consider every other living
teammate i who has not fired a gun in ticks -31 through 0. At +8, +16,
+32 and +64 require round ongoing and no discharge, incoming firearm HP or
death for i through the update. Verify no personal outgoing gun HP either.
Exclude all-zero replay frames only when at or before the update. This drops
6, 6, 6 and 8 candidate rows respectively. No filtering by ally survival
except in stated subgroups. Plant may already have occurred by an update.
No knowledge of the source identity assumed. Use public rosters and shared
friendly telemetry. Anonymous pulses use estimated 1100-unit player_sound
step and 2000-unit firearm-event radii. Interpolate pose using frames no
later than the cutoff. Discard 125ms bins with friendly activity of the
same kind. Self is omitted. No message means no pulse. Screen flags use
map rays and smoke ellipsoids, nominal field of view, scope and a positive
flash-field mask. None establish awareness, support intent or causality.

All outcomes through injury +192 ticks or earlier round end. First means
i discharges a gun before receiving opposing gun damage or dying. Caught
means damaged before firing. Support and After split First strictly before
or after j dies. No requirement that i shoot at the attacker. Assist means
i deals gun HP to j's initial attacker before taking gun HP or dying. Cover
and Reply split Assist strictly before or after j dies. Same-tick ties
in these splits count as neither. Trade means the original attacker kills
j, then i kills that attacker after both the update and j's death by any
weapon. Slow and Late require First at least 32 and 64 ticks from update.
Delay_support adds the 32-tick minimum to Support. Prime is First before
j's next gun injury. Snap is First in under 16 ticks from update.

Ridge fits by landmark exclude both teams, map and tournament. Frozen
refits Valeview forward features measured at impact. Status updates
health, utility proxies, gear and friendly firing. Screen adds refreshed
visible presence. Motion adds relative movement and orientation since
injury. Stale uses an equal period before injury and Wrong uses another
living helper, cyclic with self fallback. Team adds anonymous pulse totals
over living friends and j, Cue adds observer pulses, Swap substitutes a
peer, Prior reuses the half second ending at injury. Separate fits Cue
independently for live and dead j. Reaction also adds change from earlier
motion. Parts rows add Turn and Slide independently over Screen. Angle
rows freeze i's starting pose and add only actual, earlier, peer or
reversed yaw increments over displacement, sound and sight. Reversal can
preserve useful information. Positive gain favors named model. Intervals
resample series with fixed forecasts. Multiple exploratory comparisons.

First alerts select earliest qualifying update per round across all
injuries, then highest score, lowest i, j, e and age. Lead is median
seconds after update on successful forecasts. Columns a8 through a64
count selected clocks per age. Full counts successes with the whole
horizon observed. Calibration gain is observed minus predicted. Wins
rows compare retrospective team wins with a separate friendly-only Cue
forecast on fixed alerts. Live denotes survival of j through the horizon,
gone means already dead at update. Local tick and clock are absolute
injury and update times. Outcome times are relative to injury, missing
999. k indexes Valeview and e indexes Refugegrid. Unprefixed forecasts
use Cue, split_ uses Separate and base_ uses Screen."""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap
from valeview16 import assemble, corridor

AGES = np.array([8, 16, 32, 64])


def rays_at(d, z, ep):
    from perception16 import frame
    from recoverfield16 import rays

    # No visibility or sound source lookup beyond the observer's cutoff.
    a, b = np.where(AGES[:, None] < z["remaining"][ep])
    e = ep[b]
    pose = z["x"][e, np.searchsorted(z["off"], AGES[a])]
    meta = d.iloc[z["r"][e]].reset_index(drop=True)
    clock = (z["tick"][e] + AGES[a] - z["start"][e]) / 64
    wall, smoke = rays(meta, pose, clock)
    side = np.arange(10) // 5
    screen = wall & ~smoke & frame(pose, pose[:, :, 10] > 0)[1] & (side[:, None] != side)
    shown = np.zeros((len(AGES), len(ep), 10), bool)
    shown[a, b] = screen.any(-1) & (pose[:, :, 14] <= 0)
    return shown


def cues(d, z, ep):
    file = OUT / "wakeview-signals-local.npz"
    if file.exists():
        with np.load(file) as f:
            np.testing.assert_array_equal(f["ep"], ep)
            np.testing.assert_array_equal(f["ages"], AGES)
            return {k: f[k] for k in ["sound", "shots", "shown", "enemy_kill"]}
    shown = rays_at(d, z, ep)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    assert (np.diff(raw[:, 0]) >= 0).all()
    # 125ms bins relative to the initial injury. Include the cutoff tick.
    signals = np.zeros((len(ep), 10, 2, 12), bool)
    shots = np.zeros((len(ep), 10, 12), int)
    killed = np.zeros(len(ep), bool)
    for ix, e in enumerate(ep):
        r = z["r"][e]
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, when, who, victim, gun, kind, _ = raw[lo:hi].T
        lag = when - z["tick"][e]
        killed[ix] = np.any((kind == 1) & (who == z["i"][e]) & (victim == z["j"][e]) & (lag >= 1) & (lag <= 192))
        m = (lag > -32) & (lag <= 64) & (who >= 0) & ((kind == 3) | ((kind == 2) & (gun == 1)))
        delta = lag[m]
        slot = who[m]
        channel = (kind[m] == 2).astype(int)
        bin_id = (delta + 31) // 8
        fired = channel == 1
        np.add.at(shots[ix], (slot[fired], bin_id[fired]), 1)
        end = np.searchsorted(z["off"], delta)
        start = end - 1
        weight = ((delta - z["off"][start]) / (z["off"][end] - z["off"][start]))[:, None, None]
        pos = (1 - weight) * z["x"][e, start, :, :3] + weight * z["x"][e, end, :, :3]
        dist = np.linalg.norm(pos - pos[np.arange(len(slot)), slot, None], axis=2)
        listener = np.arange(10)[:, None]
        heard = (np.where(fired, 2000, 1100) >= dist.T) & (listener != slot)
        code = (listener * 2 + channel) * 12 + bin_id
        same = listener // 5 == slot // 5
        all_bins = np.bincount(code[heard], minlength=240)
        ally = np.bincount(code[heard & same], minlength=240)
        signals[ix] = ((all_bins > 0) & (ally == 0)).reshape(10, 2, 12)
    # Keep only unmatched cue counts. Shooter identity above is for a
    # retrospective trade outcome and is never a feature or filter.
    result = dict(shown=shown, sound=signals, shots=shots, enemy_kill=killed)
    np.savez_compressed(file, **result, ep=ep, ages=AGES)
    return result


def model_data():
    d = development()[0]
    base, out, (x, spec) = assemble()
    x = corridor(d, base, x, spec)[:, spec["forward"]]
    z = read()
    ep, index = np.unique(base["e"], return_inverse=True)
    signals = cues(d, z, ep)
    rows = np.arange(len(index))
    for a, key in enumerate(["steps", "noise"]):
        np.testing.assert_array_equal(signals["sound"][index, base["i"], a, :4].sum(1), base[key])
    np.testing.assert_array_equal(signals["shots"][index, base["i"], :4].sum(1) == 0, base["quiet"])
    with np.load(OUT / "valeview-local.npz") as f:
        np.testing.assert_array_equal(f["e"], base["e"])
        np.testing.assert_array_equal(f["seen32"], signals["shown"][2, index, base["i"]])
    yield d
    for n, age in enumerate(AGES):
        alive = base["quiet"] & (z["remaining"][base["e"]] > age)
        alive &= np.minimum.reduce([out["fire"], out["lag"], out["death"]]) > age
        # All-zero demo frames would invent movement or audibility,
        # notably in the older -16 tick history. No future frame checks.
        missing = (np.abs(z["x"][:, z["off"] <= age]).sum((2, 3)) == 0).any(1)
        alive &= ~missing[base["e"]]
        k = rows[alive]
        t = {key: base[key][k] for key in ["r", "i", "j", "tick", "e", "gap", "nearest"]}
        t.update(k=k, age=np.full(len(k), age), clock=t["tick"] + age)
        u = {key: value[k] for key, value in out.items()}
        assert np.all(u["outgoing"] > age)
        u["enemy_kill"] = signals["enemy_kill"][index[k]]
        mat, forms = features(t, z, x[k], signals, index[k], n)
        assert np.all(t["ally_live"] == (u["ally_dead"] > age))
        yield t, u, mat, forms


def features(t, z, initial, signals, index, n):
    i, j, e = t["i"], t["j"], t["e"]
    age = AGES[n]
    look = np.searchsorted(z["off"], [age, 0, -age])
    assert np.all(z["off"][look] == [age, 0, -age])
    now, hit, old = [z["x"][e, h] for h in look]
    row = np.arange(len(e))
    side = np.arange(10) // 5 == i[:, None] // 5
    live = now[:, :, 5] > 0
    teammate = side & live
    helpers = teammate & (np.arange(10) != j[:, None])
    assert helpers[row, i].all()
    order = (i[:, None] + np.arange(1, 6)) % 5 + 5 * (i[:, None] // 5)
    alt = order[row, helpers[row[:, None], order].argmax(1)]
    shown = signals["shown"][n, index]
    stop = 4 + age // 8
    pulse = signals["sound"][index]
    shots = signals["shots"][index]
    step, loud = pulse[:, :, :, stop - 4 : stop].sum(3).transpose(2, 0, 1)
    fire = shots[:, :, stop - 4 : stop].sum(2)
    assert not fire[row, i].any()
    target = hit[row, j]
    state = now[row, i]
    close = np.exp(-t["gap"] / 500)
    own = shown[row, i]
    ally_live = live[row, j]
    ready = (state[:, 8] > 0) & (state[:, 9] == 0) & (state[:, 14] <= 0)

    def gaze(pos):
        theta = np.deg2rad(pos[:, 3])
        return np.c_[np.cos(theta), np.sin(theta)]

    forward = gaze(target)

    def motion(a, b, slot):
        p = a[row, slot]
        q = b[row, slot]
        off = target[:, :2] - p[:, :2]
        direction = off / np.linalg.norm(off, axis=1).clip(min=1)[:, None]
        delta = q[:, :2] - p[:, :2]
        prev = gaze(p)
        end = gaze(q)
        dx = end - prev
        speed = np.linalg.norm(delta, axis=1) * 0.25 / age
        advance = (delta * direction).sum(1) * 0.25 / age
        align = (end * forward).sum(1)
        cover = off - delta + 600 * forward
        aim = (cover * end).sum(1) / np.linalg.norm(cover, axis=1).clip(min=1)
        turn = (direction * dx).sum(1)
        change = (forward * dx).sum(1)
        f = np.c_[
            speed,
            advance,
            turn,
            change,
            align,
            aim,
            (end * direction).sum(1),
            (end * prev).sum(1),
            speed > 0.7,
            speed < 0.1,
            (delta * end).sum(1) * 0.25 / age,
        ]
        return f

    m = motion(hit, now, i)
    before = motion(old, hit, i)
    other = motion(hit, now, alt)
    t.update(
        ally_live=ally_live,
        multi=i != alt,
        seen=own,
        steps=step[row, i],
        loud=loud[row, i],
        ready=ready,
        ally_seen=shown[row, j],
        health=state[:, 5],
        ally_hp=now[row, j, 5],
        ally_shots=fire[row, j],
        flash=state[:, 14] > 0,
        advance=m[:, 1],
        turn=m[:, 2],
        speed=m[:, 0],
        align=m[:, 4],
    )
    state_info = np.c_[
        state[:, 5:8] / [100, 100, 5000],
        state[:, 8].clip(0, 30) / 30,
        state[:, 8] <= 0,
        state[:, 9:12],
        state[:, 14] > 0,
        ally_live,
        now[row, j, 5] / 100,
        teammate.sum(1),
        (live & ~side).sum(1),
        now[row, j, 5] < target[:, 5],
        ally_live * close,
        ready,
        ready * close,
        fire[row, j].clip(max=6) / 6,
        fire[row, j] > 0,
        (fire * teammate).sum(1).clip(max=12) / 12,
        (teammate & (fire > 0)).sum(1),
        ((now[:, :, 5] < hit[:, :, 5]) & side).sum(1),
    ]
    sight = np.c_[own, shown[row, j], (shown & teammate).sum(1), own * close, own * ready, ally_live * own]

    def response(v):
        return np.c_[v, v * close[:, None]]

    def heard(block, slot):
        a, b = block[row, slot].sum(2).T
        return np.c_[a / 4, b / 4, a > 0, b > 0, (a > 0) * close, (b > 0) * close, (a > 0) * m[:, 1], (b > 0) * m[:, 1]]

    last = pulse[:, :, :, stop - 4 : stop]
    current = heard(last, i)
    new = np.c_[(step * teammate).sum(1) / 8, (loud * teammate).sum(1) / 8, step[row, j] / 4, loud[row, j] / 4]

    # Separate displacement and pure rotation. Bearings here use
    # injury-time positions so subsequent rotation never substitutes
    # for movement and vice versa.
    def decompose(a, b, k):
        p = a[row, k]
        q = b[row, k]
        offset = target[:, :2] - p[:, :2]
        direction = offset / np.linalg.norm(offset, axis=1).clip(min=1)[:, None]
        delta = q[:, :2] - p[:, :2]
        point = offset + 600 * forward
        aim = point / np.linalg.norm(point, axis=1).clip(min=1)[:, None]
        head = gaze(q)
        base = gaze(p)

        def dot(left, right):
            return (left * right).sum(1)

        velocity = delta * (0.25 / age)
        speed = np.linalg.norm(velocity, axis=1)
        slide = np.c_[
            speed,
            dot(velocity, direction),
            dot(velocity, forward),
            dot(velocity, base),
            dot(velocity, aim),
            speed < 0.1,
            speed > 0.7,
        ]
        turn = np.c_[
            dot(head, direction),
            dot(head, forward),
            dot(head, aim),
            dot(head, base),
            dot(head - base, direction),
            dot(head - base, forward),
            dot(head - base, aim),
        ]
        return response(slide), response(turn)

    slide, turn = decompose(hit, now, i)
    other_slide, other_turn = decompose(hit, now, alt)
    past_slide, past_turn = decompose(old, hit, i)
    blocks = dict(
        status=state_info,
        screen=sight,
        motion=response(m),
        stale=response(before),
        wrong=response(other),
        team=new,
        cue=current,
        prior=heard(pulse[:, :, :, :4], i),
        swap=heard(last, alt),
        reaction=response(m - before),
        slide=slide,
        turn=turn,
    )
    forms = {"frozen": np.arange(initial.shape[1])}
    refs = dict(
        status="frozen",
        screen="status",
        motion="screen",
        stale="screen",
        wrong="screen",
        team="motion",
        cue="team",
        prior="team",
        swap="team",
        reaction="cue",
        slide="screen",
        turn="screen",
    )
    start = initial.shape[1]
    for key, arr in blocks.items():
        forms[key] = np.r_[forms[refs[key]], start : start + arr.shape[1]]
        start += arr.shape[1]
    forms["joint"] = np.r_[forms["slide"], forms["turn"][len(forms["screen"]) :]]
    for name, block, base in [
        ("alt_turn", other_turn, "slide"),
        ("past_turn", past_turn, "slide"),
        ("alt_slide", other_slide, "turn"),
        ("past_slide", past_slide, "turn"),
    ]:
        forms[name] = np.r_[forms[base], start : start + block.shape[1]]
        blocks[name] = block
        start += block.shape[1]

    # Isolate changes in yaw. Freeze the observer's initial location and
    # heading, then add only the change recorded on the selected player.
    def offset(change):
        baseline = hit[row, i]
        position = target[:, :2] - baseline[:, :2]
        anchor = position + 600 * forward
        end = np.deg2rad(baseline[:, 3] + change)
        gaze2 = np.c_[np.cos(end), np.sin(end)]

        def similarity(direction):
            return (gaze2 * direction).sum(1) / np.linalg.norm(direction, axis=1).clip(min=1)

        return response(
            np.c_[similarity(position), similarity(anchor), similarity(forward), np.cos(np.deg2rad(change))]
        )

    # Use a common sound, sight and motion context with no observer yaw
    # changes. The unrotated cue interactions here use translation only.
    start_cols = np.r_[forms["slide"], forms["cue"][len(forms["motion"]) :]]
    forms["context"] = start_cols
    variants = dict(
        next=now[row, i, 3] - hit[row, i, 3],
        previous=hit[row, i, 3] - old[row, i, 3],
        substitute=now[row, alt, 3] - hit[row, alt, 3],
        reverse=hit[row, i, 3] - now[row, i, 3],
    )
    for key, change in variants.items():
        blocks[key] = offset(change)
        forms[key] = np.r_[start_cols, start : start + blocks[key].shape[1]]
        start += blocks[key].shape[1]
    t["aim_gain"] = blocks["next"][:, 1] - offset(np.zeros_like(i))[:, 1]
    return np.column_stack([initial, *blocks.values()]), forms


def labels(t, u):
    fire, lag, death, answer, fall = [u[k] for k in ["fire", "lag", "death", "answer", "ally_dead"]]
    first = fire < np.minimum(lag, death)
    assist = answer < np.minimum(lag, death)
    caught = lag < fire
    slow = fire - t["age"] >= 32
    late = fire - t["age"] >= 64
    return dict(
        first=first,
        support=first & (fire < fall),
        after=first & (fire > fall),
        assist=assist,
        cover=assist & (answer < fall),
        reply=assist & (answer > fall),
        caught=caught,
        slow=first & slow,
        late=first & late,
        prime=first & (fire < u["lost"]),
        safe=first & (lag == 999) & (death == 999),
        both=first & (death == 999) & (fall == 999),
        pair=assist & (death == 999) & (fall == 999),
        slower=assist & (answer - t["age"] >= 32),
        trade=u["enemy_kill"] & (u["assist_kill"] > t["age"]) & (u["assist_kill"] > fall) & (u["assist_kill"] <= 192),
        delay_support=first & (fire < fall) & slow,
        delay_after=first & (fire > fall) & slow,
        snap=first & (fire - t["age"] < 16),
        gone=~t["ally_live"],
        live=fall == 999,
    )


def splitfit(d, t, u, x, spec, rows):
    y = labels(t, u)
    r = t["r"]
    age = t["age"][0]
    y["win"] = d.win.to_numpy()[r] == (t["i"] < 5)
    keys = list(y)
    raw = np.column_stack([y[k] for k in keys])
    scores = fit(d, r, x, raw, spec)
    p = {key: dict(zip(keys, value.T, strict=True)) for key, value in scores.items()}
    selected = np.full(raw.shape, np.nan)
    for alive in [True, False]:
        m = t["ally_live"] == alive
        keep = spec["cue"]
        selected[m] = fit(d, r[m], x[m], raw[m], dict(cue=keep))["cue"]
    assert np.isfinite(selected).all()
    p["separate"] = dict(zip(keys, selected.T, strict=True))
    # Even a pooled model should not receive penalties for an impossible outcome.
    for model in p.values():
        model["support"][~t["ally_live"]] = 0
        model["cover"][~t["ally_live"]] = 0
        model["after"][~t["ally_live"]] = model["first"][~t["ally_live"]]
        model["reply"][~t["ally_live"]] = model["assist"][~t["ally_live"]]
    tests = [
        ("status", "frozen"),
        ("screen", "status"),
        ("motion", "screen"),
        ("motion", "stale"),
        ("motion", "wrong"),
        ("team", "motion"),
        ("cue", "team"),
        ("cue", "swap"),
        ("cue", "prior"),
        ("reaction", "cue"),
        ("separate", "cue"),
    ]
    for group, m in dict(all=r >= 0, alive=t["ally_live"], dead=~t["ally_live"], multi=t["multi"]).items():
        ci = bootstrap(d, r[m])
        for target in ["first", "slow", "support", "after", "assist", "cover", "reply", "caught", "win"]:
            if (target in ("cover", "support", "after", "reply") and group != "alive") or (
                group == "multi" and target not in ("first", "assist")
            ):
                continue
            for model, ref in tests:
                if group == "multi" and ref not in ("wrong", "swap"):
                    continue
                if group != "all" and ref in ("frozen", "status", "prior") and target not in ("first", "assist"):
                    continue
                a = p[model][target][m]
                v = (a - y[target][m]) ** 2
                w = (p[ref][target][m] - y[target][m]) ** 2
                rows.append(
                    dict(
                        scope=group,
                        age=age,
                        target=target,
                        model=model,
                        ref=ref,
                        n=len(a),
                        rate=y[target][m].mean(),
                        estimate=a.mean(),
                        brier=v.mean(),
                        baseline=w.mean(),
                        **ci(w - v),
                    )
                )
    direction(d, t, y, p, rows)
    for side, m in [("live", t["ally_live"]), ("dead", ~t["ally_live"])]:
        ci = bootstrap(d, r[m])
        for key in ["support", "cover"] if side == "live" else ["first", "assist"]:
            for ref in ["context", "previous", "substitute", "reverse"]:
                a = (p["next"][key][m] - y[key][m]) ** 2
                b = (p[ref][key][m] - y[key][m]) ** 2
                rows.append(
                    dict(
                        scope="angle_" + side,
                        model="next",
                        ref=ref,
                        n=len(a),
                        age=age,
                        target=key,
                        brier=a.mean(),
                        baseline=b.mean(),
                        **ci(b - a),
                    )
                )
    return {
        **t,
        **u,
        **p["cue"],
        **{"split_" + key: v for key, v in p["separate"].items()},
        **{"base_" + key: v for key, v in p["screen"].items()},
    }


def take(t, m, score):
    k = np.flatnonzero(m)
    order = k[np.lexsort((t["age"][k], t["e"][k], t["j"][k], t["i"][k], -score[k], t["clock"][k], t["r"][k]))]
    return order[np.unique(t["r"][order], return_index=True)[1]]


def direction(d, t, y, p, rows):
    for side, mask in [("live", t["ally_live"]), ("dead", ~t["ally_live"])]:
        ci = bootstrap(d, t["r"][mask])
        for key in ["support", "cover", "delay_support"] if side == "live" else ["first", "assist", "slow"]:
            for ref in ("screen", "turn", "slide", "past_turn", "past_slide", "alt_turn", "alt_slide"):
                a = (p["joint"][key][mask] - y[key][mask]) ** 2
                b = (p[ref][key][mask] - y[key][mask]) ** 2
                rows.append(
                    dict(
                        scope="parts_" + side,
                        target=key,
                        age=t["age"][0],
                        model="joint",
                        ref=ref,
                        n=len(a),
                        rate=y[key][mask].mean(),
                        brier=a.mean(),
                        baseline=b.mean(),
                        **ci(b - a),
                    )
                )


def alerts(d, t, y, rows):
    cuts = dict(
        first=[0.4, 0.5, 0.6],
        slow=[0.25, 0.30, 0.35],
        support=[0.20, 0.30, 0.4],
        after=[0.25, 0.35],
        assist=[0.15, 0.2],
        cover=[0.05, 0.10, 0.15],
        reply=[0.1, 0.15, 0.2],
        caught=[0.15, 0.2],
        prime=[0.2, 0.3],
        delay_support=[0.15, 0.20, 0.25],
    )
    r = t["r"]
    for group, active in dict(all=r >= 0, live=t["ally_live"], dead=~t["ally_live"]).items():
        for target, limits in cuts.items():
            if group != "live" and target in ("support", "cover", "prime", "after", "delay_support"):
                continue
            if group == "dead" and target == "reply":
                continue
            if group == "live" and target in ("caught", "assist"):
                continue
            delay = {"cover": "answer", "reply": "answer", "assist": "answer", "caught": "lag"}.get(target, "fire")
            for prefix, model in [("", "cue"), ("split_", "separate")]:
                score = t[prefix + target]
                for cut in limits:
                    k = take(t, active & (score >= cut), score)
                    if len(k) < 25:
                        continue
                    good = k[y[target][k]]
                    if not len(good):
                        continue
                    rows.append(
                        dict(
                            scope="call_" + group,
                            age=-1,
                            target=target,
                            model=model,
                            ref="calibration",
                            n=len(k),
                            rate=len(good) / len(k),
                            estimate=score[k].mean(),
                            observed=len(good),
                            false=len(k) - len(good),
                            cut=cut,
                            lead=np.median(t[delay][good] - t["age"][good]) / 64,
                            full=t["full"][good].sum(),
                            **{a: b[k].sum() for a, b in y.items()},
                            **{"a" + str(age): (t["age"][k] == age).sum() for age in AGES},
                            **bootstrap(d, r[k])(y[target][k] - score[k]),
                        )
                    )


def run():
    data = model_data()
    d = next(data)
    rows = []
    chunks = [splitfit(d, *values, rows) for values in data]
    t = {k: np.concatenate([z[k] for z in chunks]) for k in chunks[0]}
    y = labels(t, t)
    alerts(d, t, y, rows)
    result(d, t, y, rows)
    np.savez_compressed(OUT / "wakeview-local.npz", **t)
    pd.DataFrame(rows).to_csv(OUT / "wakeview.csv", index=False, float_format="%.9g")


def result(d, t, y, rows):
    r = t["r"]
    won = d.win.to_numpy()[r] == (t["i"] < 5)
    for key, cut, group in [
        ("split_support", 0.30, True),
        ("delay_support", 0.20, True),
        ("first", 0.60, False),
        ("assist", 0.20, False),
    ]:
        k = take(t, (t["ally_live"] == group) & (t[key] >= cut), t[key])
        groups = dict(
            all=r >= 0,
            first=y["first"],
            caught=y["caught"],
            no_fire=t["fire"] == 999,
            support=y["support"],
            after=y["after"],
            cover=y["cover"],
            reply=y["reply"],
            trade=y["trade"],
            no_same=y["first"] & (t["answer"] == 999),
            before_hit=y["prime"],
        )
        for scope, mask in groups.items():
            ix = k[mask[k]]
            if len(ix) < 20:
                continue
            rows.append(
                dict(
                    scope="wins_" + scope,
                    target=key,
                    model="cue",
                    ref="win",
                    n=len(ix),
                    cut=cut,
                    observed=won[ix].sum(),
                    estimate=t["win"][ix].mean(),
                    rate=won[ix].mean(),
                    **bootstrap(d, r[ix])(won[ix] - t["win"][ix]),
                )
            )


if __name__ == "__main__":
    run()
