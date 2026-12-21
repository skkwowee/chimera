"""How much does an enemy covering a step change a team's site value?

Each step is the last recorded in a half-second bin. Use positive age
up to 64 ticks and the 1100-unit recorded radius. Interpolate opponent
position at the event from samples surrounding it, then hold the
horizontal bearing from that position to the emitting location fixed.
Compare yaw at the pause with yaw from the sample at or before emission.
Actual audio receipt, intent and causal effects are unobserved. A turn
requires a cue at least 16 ticks old and >15 degrees of yaw improvement.
The current-angle test alone does not require a change in orientation.

Reconstruct Yarn relay_short before applying three site adjustments.
1. Discount a player's signed current site access by .015 if facing a
step within 25 degrees and 128 vertical units. Multiply by 1.5 before
75 seconds. These are height and heading tests, with no view requirement.
2. Credit .009 of a different living source-side player's current access
if outside that opponent's current 45-degree arc. No step is necessary
from this third player and the distance to this player is unrestricted.
3. Repeat the .08 Yarn step movement term for allied progress when a
teammate emitting a step in opponent range made no positive progress.
Access combines exp(-route/850) and unique lead over teammates on the
focused site plus half-weight on the alternate. Progress compares the
last second, holding site identity and surviving roster fixed. Preserve
the Yarn in-zone idle gate and the Umber 15-second resolution masses.

Controls group_* average actor masks over all living teammates before
pricing. This is the expected correction under permutation, preserving
how many received, covered other angles and qualified for the movement
term on each side. The simpler fan_screen excludes adjustment 3 and
keeps the .015 weight throughout.

The joint candidate fan_early_pressure and the simpler fan_screen were
chosen after exploring 636 correlated variants including actor, heading,
motion, weight and phase changes on these same development panels.
Retain targeted controls here. All estimates are exploratory. Four
panels overlap, and intervals over series omit selection and refitting
variance. Clock weights each pause equally. Review balances series,
round and pause. Bias is predicted minus observed T win rate. ECE uses
ten fixed equal-width probability bins. All decision inputs precede or
coincide with the pause. No future duration is an input at inference.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from larchearly16 import LINK, WIN, joint
from order16 import weights
from tarnearly16 import compare
from yarnflow16 import SIDE, SIGN, load


def cues(z, source):
    # Sparse directed index at the recorded event.
    live = z["live"]
    x = z["pose"]
    i, b, k = np.where((source[..., 0] > 0) & live[:, None, :])
    age = source[i, b, k, 1] + 32 * (3 - b)
    keep = (age > 0) & (age <= 64)
    i, b, k, age = (a[keep] for a in (i, b, k, age))
    frac = source[i, b, k, 1, None, None] / 32
    loc = x[i, b, :, :3] * frac + x[i, b + 1, :, :3] * (1 - frac)
    diff = source[i, b, k, None, 3:6] - loc
    dist = np.linalg.norm(diff, axis=2)
    potential = live[i] & (SIDE[k, None] != SIDE[None])
    a, j = np.where(potential & (dist <= 1100))
    delta = diff[a, j]
    i, b, k, age = (v[a] for v in (i, b, k, age))
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    stamp = b + ((age % 32) == 0)

    def angle(t, listener=j):
        turn = yaw - np.deg2rad(x[i, t, listener, 3])
        return np.rad2deg(np.arccos(np.clip(np.cos(turn), -1, 1)))

    at = angle(stamp)
    now = angle(-1)
    defined = age >= 16
    toward = defined & (at - now > 15)
    same = np.abs(delta[:, 2]) <= 128
    aim = now < 25
    peer = z["peer"][i, j]
    # A placebo exchanges only the bearing holder's yaw with a living
    # teammate's, retaining listener position, distance, and source.
    valid = aim & same
    out = {}
    for key, mask in dict(
        emit=i >= 0,
        look=aim,
        low=valid,
        all=same,
        high=aim & ~same,
        prior=same & (at < 25),
        old=same & (angle(stamp - 1) < 25),
        fake=same & (angle(-1, peer) < 25),
        short=valid & (age < 32),
        long=valid & (age >= 32),
        turn=toward,
        active=valid & toward,
        hold=valid & (at < 25),
        ignore=defined & (now - at > 15),
        tight=(now < 15) & same,
        broad=(now < 45) & same,
        away=(now >= 155) & same,
        side=(now > 65) & (now < 115) & same,
    ).items():
        e = np.zeros((*live.shape, 10), bool)
        e[i[mask], k[mask], j[mask]] = True
        out[key] = e
    return out


def read():
    frame, h = development()[:2]
    with np.load(FILE) as f:
        r = f["r"]
    x = h[r, -5:]
    live = x[:, -1, :, 5] > 0
    with np.load(OUT / "fireclock-local.npz") as f:
        fire = f["age"][r]
    with np.load(OUT / "demosound-local.npz") as f:
        step = f["events"][r, -4:, :, 1]
        lag = f["events"][r, -6:-2, :, 1]
    assert np.all(step[..., 2][step[..., 0] > 0] == 1100)
    (route,) = load("wakeroute", r, "dist")
    z = dict(
        r=r,
        frame=frame.iloc[r].reset_index(drop=True),
        pose=x,
        live=live,
        fire=fire,
        peer=np.where(live, rotate(live), np.arange(10)),
        route=route,
    )
    z["step"] = cues(z, step)
    z["lag"] = cues(dict(z, pose=h[r, -7:-2]), lag)

    def control(m):
        return {key: v for key, v in cues(z, m).items() if key in ("emit", "low")}

    # Running placebo uses midpoints of half-second bins with >85 units
    # of displacement. The second placebo assumes everyone made a sound.
    fake = np.zeros_like(step)
    fake[..., 3:6] = 0.5 * (x[:, 1:, :, :3] + x[:, :-1, :, :3])
    fake[..., 1] = 16
    fake[..., 0] = np.linalg.norm(np.diff(x[..., :3], axis=1), axis=3) > 85
    z["run"] = control(fake)
    fake[..., 0] = 1
    z["all"] = control(fake)
    # Discharge age is exact, position interpolated. The 1100-unit
    # radius is a matched control only, not actual gun audibility.
    shot = np.zeros_like(step)
    i, j = np.where((fire > 0) & (fire <= 64) & live)
    b = 3 - fire[i, j] // 32
    a = (fire[i, j] % 32) / 32
    shot[i, b, j, 0] = 1
    shot[i, b, j, 1] = fire[i, j] % 32
    shot[i, b, j, 3:6] = (1 - a[:, None]) * x[i, b + 1, j, :3] + a[:, None] * x[i, b, j, :3]
    z["gun"] = control(shot)
    return z


def replace(v):
    return np.where((SIDE[:, None] == SIDE) & ~np.eye(10, dtype=bool), v[:, None], 0).max(2)


def estimate(z, s, ix):
    r = z["r"][ix]
    live = z["live"][ix]
    n = len(r)
    row = np.arange(n)
    watch, lone, team, advance, drive, focus, disabled = load(
        f"yarnflow-{s}-factors", r, "watch", "lone", "team", "advance", "drive", "focus", "disabled"
    )
    safe = (1 - drive).clip(0)
    scale = (~disabled)[:, None]
    step = {k: v[ix] for k, v in z["step"].items()}
    peer = z["peer"][ix]
    x = z["pose"][ix]
    pos = x[:, -1, :, :3]

    def swap(v):
        return v[row[:, None], peer]

    def exposure(t):
        route = z["route"][ix, :, t]
        near = np.exp(-route / 850) * live[:, None]
        one = near[row, focus]
        other = near[row, 1 - focus]

        def depth(a):
            return (a - replace(a)).clip(0)

        return one + depth(one) + 0.5 * (other + depth(other))

    here = exposure(-1)
    past = exposure(-3)
    np.testing.assert_allclose(advance, SIGN * (here - past), atol=1.0e-6)
    emitted = step["emit"].any(2)
    partners = replace(emitted)
    step_delta = -0.08 * advance * safe
    start = watch + lone + team + step_delta * partners
    initial = (start * scale).sum(1)
    candidates = {"replica": initial}

    def changed(name, delta):
        candidates[name] = initial + (delta * scale).sum(1)

    # Replace rather than supplement the earlier Yarn signal.
    def instead(name, t):
        changed("pick_" + name, step_delta * (t * 1.0 - partners))

    for key, v in step.items():
        instead(key, replace(v.any(2)))
    for key in ("lag", "run", "gun", "all"):
        instead(key, replace(z[key]["emit"][ix].any(2)))
    instead("listener", replace(step["emit"].any(1)))
    instead("self", emitted)
    instead("wrong_player", replace(swap(emitted)))
    instead("absent", 0)
    # A member of the emitter's team must not be the sole source of
    # that particular cue. Subtract the player's own edge, per opponent.
    delta = pos[:, :, None, :2] - pos[:, None, :, :2]
    angle = np.arctan2(delta[..., 1], delta[..., 0]) - np.deg2rad(x[:, -1, None, :, 3])
    split = np.cos(angle) < np.cos(np.deg2rad(45))
    rival = (SIDE[:, None] != SIDE) & live[:, :, None] & live[:, None]

    def separate(e):
        return (e.sum(1, keepdims=True) - e > 0) & rival

    def allies(e):
        return (separate(e) & split).any(2)

    assert not (step["emit"] & ~rival).any()
    edges = step["low"]
    recipient = edges.any(1)
    wide = allies(edges)
    early = z["frame"].seconds.to_numpy()[ix] < 75
    stall = advance * SIGN <= 0
    extra = replace(emitted & stall)
    risk = 0.015 * SIGN * here
    power = 1 + 0.5 * early[:, None]
    tax = risk * recipient
    rebate = -0.6 * risk * wide
    pressure = step_delta * extra
    screen = tax + rebate
    full = tax * power + rebate + pressure
    # Keep movement and coverage fixed and replace one signal.
    changed("fan_screen", screen)
    changed("fan_pressure", screen + pressure)
    changed("fan_early", tax * power + rebate)
    changed("fan_early_pressure", full)
    changed("fan_only_pressure", pressure)
    changed("fan_no_third", tax * power + pressure)
    changed("fan_no_listener", rebate + pressure)
    changed("fan_no_phase", tax * 1.25 + rebate + pressure)
    changed("fan_swap_holder", risk * swap(recipient) * power + rebate + pressure)
    changed("fan_swap_ally", tax * power - 0.6 * risk * swap(wide) + pressure)
    changed("fan_all_ally", tax * power - 0.6 * risk * separate(edges).any(2) + pressure)
    changed("fan_in_arc", tax * power - 0.6 * risk * (separate(edges) & ~split).any(2) + pressure)
    changed("fan_source", tax * power - 0.6 * risk * edges.any(2) + pressure)
    changed("fan_smaller", 0.5 * full)
    changed("fan_stronger", 1.5 * full)
    changed("fan_reverse", -full)
    changed("fan_no_access", 0.015 * SIGN * (recipient * power - 0.6 * wide) + pressure)
    changed("fan_no_aim", tax * power + rebate - 0.08 * advance * extra)
    changed("fan_old_access", 0.015 * SIGN * past * (recipient * power - 0.6 * wide) + pressure)
    # Exact expected mask under a uniform within-side shuffle, instead
    # of one arbitrary cyclic permutation. Keep each side's counts.
    count = live.reshape(n, 2, 5).sum(2)[:, SIDE]

    def pool(mask):
        total = (mask * live).reshape(n, 2, 5).sum(2)[:, SIDE]
        return total / count.clip(min=1) * live

    group1 = risk * pool(recipient) * power
    group2 = -0.6 * risk * pool(wide)
    group3 = step_delta * pool(extra)
    changed("group_holder", group1 + rebate + pressure)
    changed("group_ally", tax * power + group2 + pressure)
    changed("group_move", tax * power + rebate + group3)
    changed("group_full", group1 + group2 + group3)
    changed("group_count", group1 + group2)
    for key, v in step.items():
        changed("lock_" + key, risk * v.any(1))
        changed("angle_" + key, risk * v.any(1) * power - 0.6 * risk * allies(v) + pressure)
    for key, m in dict(
        wait=emitted,
        move=emitted & ~stall,
        wrong=swap(emitted) & stall,
        reverse=emitted & (advance * SIGN >= 0),
        past=emitted & (past <= exposure(-5)),
        holder=step["emit"].any(1) & stall,
        turn=step["turn"].any(2) & stall,
        peer=swap(emitted & stall),
        all=live & stall,
    ).items():
        changed("stall_" + key, tax * power + rebate + step_delta * replace(m))
    # Replace both the original activity and inferred angular response
    # in the extra correction, retaining the exact underlying Yarn forecast.
    for key in ("lag", "run", "gun", "all"):
        v = z[key]["low"][ix]
        w = z[key]["emit"][ix]
        moved = risk * v.any(1) * power - 0.6 * risk * allies(v)
        changed("joint_" + key, moved + step_delta * replace(w.any(2) & stall))
        changed("cue_" + key, moved + pressure)
        changed("trigger_" + key, tax * power + rebate + step_delta * replace(w.any(2) & stall))
    flags = dict(
        steps=emitted.any(1),
        turn=step["turn"].any((1, 2)),
        near=recipient.any(1),
        guns=(z["fire"][ix] >= 0).any(1),
        quiet=(z["fire"][ix] < 0).all(1),
        vertical=step["high"].any((1, 2)),
        late=~early,
        early=early,
        entangled=wide.any(1),
        none=~recipient.any(1),
        busy=(extra * live).any(1),
    )
    factors = dict(
        r=r,
        initial=initial,
        source=emitted,
        recipient=recipient,
        wide=wide,
        stall=stall,
        extra=extra,
        edges=edges,
        step=step["emit"],
        turn=step["turn"],
        tax=tax * power * scale,
        rebate=rebate * scale,
        pressure=pressure * scale,
        full=full * scale,
        disabled=disabled,
        here=here,
        focus=focus,
        advance=advance,
    )
    np.testing.assert_allclose(initial + factors["full"].sum(1), candidates["fan_early_pressure"])
    np.savez(OUT / f"zephyrflow-{s}-factors-local.npz", **factors)
    return candidates, flags


MODEL = "fan_early_pressure"


def calibrate(y, p, w):
    i = np.minimum((10 * p).astype(int), 9)
    e = w * (p - y)
    return dict(
        mean=w @ p,
        rate=w @ y,
        bias=e.sum(),
        ece10=abs(np.bincount(i, e, minlength=10)).sum(),
        correct=w @ ((p > 0.5) == y),
        calls=int((p > 0.5).sum()),
    )


def score(z, s, rows):
    with np.load(FILE) as f:
        ix = np.flatnonzero(f[s + "_test"].any(0))
    r = z["r"][ix]
    frame = z["frame"].iloc[ix].reset_index(drop=True)
    y = frame.win.to_numpy()
    delta, flags = estimate(z, s, ix)
    for policy in ("clock", "review"):
        (base,) = load(f"umberjoint-{s}-{policy}", r, "blend")
        (ref,) = load(f"yarnflow-{s}-{policy}", r, "relay_short")
        prior = base @ WIN
        flow = base @ LINK
        p = {k: (prior + change).clip(flow[:, 3], 1 - flow[:, 2]) for k, change in delta.items()}
        np.testing.assert_allclose(p.pop("replica"), ref @ WIN, atol=2e-7)
        p["yarn"] = ref @ WIN
        bank = {k: dict(win=(v - y) ** 2) for k, v in p.items()}
        tests = [("yarn", k) for k in p if k != "yarn"]
        tests.extend((k, MODEL) for k in p if k not in ("yarn", MODEL) and not k.startswith(("pick_", "lock_")))
        start = len(rows)
        compare(rows, s, policy, "all", frame, bank, tests, r >= 0)
        selected = (
            "yarn",
            MODEL,
            "fan_screen",
            "fan_early",
            "fan_swap_holder",
            "fan_swap_ally",
            "fan_no_third",
            "fan_no_listener",
            "angle_prior",
            "angle_turn",
            "angle_look",
            "joint_run",
            "joint_lag",
            "joint_all",
            "joint_gun",
            "stall_wrong",
            "fan_pressure",
            "angle_active",
            "angle_fake",
            "stall_peer",
            "stall_holder",
            "group_full",
            "group_ally",
            "group_move",
            "group_holder",
        )
        cond = base[:, [1, 3]] / flow[:, :2].clip(1e-10)
        np.savez(OUT / f"zephyrflow-{s}-{policy}-local.npz", r=r, **{k: joint(flow, cond, p[k]) for k in selected})
        loss = {k: dict(log=-np.log(np.where(y, p[k], 1 - p[k]).clip(1.0e-9))) for k in selected}
        compare(
            rows, s, policy, "all", frame, loss, [("yarn", k) for k in selected[1:]] + [("group_full", MODEL)], r >= 0
        )
        w = weights(frame) if policy == "review" else np.full(len(r), 1 / len(r))
        stats = {k: calibrate(y, v, w) for k, v in p.items()}
        for d in rows[start:]:
            d.update({"ref_" + key: v for key, v in stats[d["ref"]].items()})
            d.update(stats[d["model"]])
        pairs = [
            ("group_full", MODEL),
            ("yarn", MODEL),
            ("yarn", "fan_screen"),
            ("joint_run", MODEL),
            ("fan_swap_ally", MODEL),
        ]
        for label, mask in flags.items():
            if mask.sum() > 20:
                compare(rows, s, policy, label, frame, bank, pairs, mask)
    print(s, flush=True)


def main():
    z = read()
    rows = []
    for s in SPLITS:
        score(z, s, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zephyrflow.csv", index=False, float_format="%.10f")
    tab = df.query("scope=='all' and ref=='yarn' and task=='win'").pivot(
        columns=["split", "policy"], index="model", values="gain"
    )
    print(
        (
            1e6
            * tab.loc[
                [
                    MODEL,
                    "fan_screen",
                    "angle_active",
                    "joint_run",
                    "joint_lag",
                    "group_full",
                    "fan_swap_ally",
                    "stall_peer",
                ]
            ]
        )
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()
