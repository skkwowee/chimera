"""Can friendly movement explain a personal step warning? Development only.

Every live player at a preplant clock. Reuse crestview16 personal history,
screen presence, static map, gunfire, clock and anonymous step bits. The
only additional positional information is friendly. Aggregate nonself
step cues into binary intervals. Separately record teammate pulses in
range. Compare these to identify unmatched cues.
No hidden opponent history, team assignment of unknown sounds, enemy
identity, opponent coordinates, counts or trajectories enter a predictor.
A gunshot in team features is a teammate's own discharge, not an inferred
enemy cue. These are offline replay estimates. Access to teammate state
assumes shared team telemetry. No evidence of actual sound perception.

The only message available per emitter per half second is its last
step. Use its reported radius and interpolated listener pose just as
in crestview16. Missing messages score zero. Fine uses 125 ms bins of
the retained messages. This cannot recover overwritten events, and
two sounds can mask one another. For both time scales raw anonymous
bits minus friendly bits already span the simple unmatched count.
Discount tests the finer alignment and personalized interactions rather
than claiming that subtracting bits by itself constitutes a new signal.
The movement-only control approximates a teammate step by at least
80 units horizontal travel per half second within 1100 units at bin end.

Team adds ally movement, spacing, HP loss, firing and local step exposure
to the personal phase baseline with no anonymous sound. Raw adds back
personal anonymous half-second cues. Wrong and lag use other listener
or older cue blocks on top of identical controls. Peer means a cyclic
living teammate where available. React pairs unmatched activity 32..63
ticks ago with own movement in the subsequent half second. Before uses
earlier movement instead. No subsequent sampled state is an input.
All models are clipped ridge fits excluding both test teams, event and
map. Positive Brier gain favors the named model. Series bootstrap limits
are pointwise with predictions held fixed. Hurt is positive opposing
firearm HP damage to self and death includes all causes. Both use ticks
1..128 through round end, keeping early terminations as negatives.

Quiet means no self gunfire or HP decline and no sampled enemy in own
potential sight in the last second. First takes one earliest quiet clock
per player-round. Alerts take the earliest qualifying clock per player-
round in each scope. Lead counts successes at least one second ahead.
Median is in seconds.

The fine contrast equals a positive difference between anonymous and
friendly occupied-bin counts. It need not encode any order of sounds.
Counts and pulses fit linear terms for both counts or all occupancy
bits. Quarter uses 250 ms bins, shifted rotates ally bins by 250 ms
within each half second, wide allows matches within one adjacent bin.
No feedback from later than the cutoff affects these comparisons.
Solo adds anonymous counts to clock. Cadence adds ally features with
a count of sub-bins containing a teammate moving at 160 units per second
or more within 1100 units at that sub-bin end. Radar discounts anonymous
activity via that motion proxy. Stale shifts the proxy by two bins.
These motion comparisons do not use friendly emission timestamps.
A turn or braking after an event need not be a response to that event.

Paired and delayed compare quiet players at one team-clock who each
have a step cue. Average separately among those with excess activity
and without it, then equally across team-clocks where both are present.
Coarse requires all half-second cues matched. Twin requires both halves
occupied and matched with no self step. Stable requires no self step,
no estimated current blindness and estimated loaded weapon. T and CT
split coarse. Gain means risk gap. Delayed counts only events 64..128
ticks ahead, with earlier events scoring zero. Residual subtracts the
model gap. Matched in Brier means all 125 ms cues matched. Mixed means
all coarse cues matched but at least one fine cue unmatched. Initial
keeps the earliest qualifying coarse pair per side per round. In the
equal_occupied and equal_friendly rows, further match each coarse
pair on number of anonymous or friendly 125 ms intervals respectively,
weighting each eligible clock by count stratum combination equally.
"""

import numpy as np
import pandas as pd
from crestview16 import features, targets
from gapfresh16 import rotate
from history16 import OUT, development
from prismcue16 import ridge
from rotateroute16 import bootstrap


def messages(h, pre, foot):
    any_cue = []
    friendly = []
    run = []
    slot = np.arange(10)
    allies = (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
    for age in range(4):
        m = foot[pre, -1 - age]
        now = h[pre, -1 - age]
        past = h[pre, -2 - age]
        u = now[:, :, None, :3]
        old = past[:, :, None, :3]
        f = m[:, None, :, 1, None] / 32
        d = np.linalg.norm(u * (1 - f) + old * f - m[:, None, :, 3:6], axis=-1)
        reach = (d <= m[:, None, :, 2]) & (m[:, None, :, 0] > 0) & ~np.eye(10, dtype=bool)
        for bin_id in range(4):
            pulse = reach & (m[:, None, :, 1] // 8 == bin_id)
            any_cue.append(pulse.any(2))
            friendly.append((pulse & allies).any(2))
        speed = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2)
        in_range = np.linalg.norm(u - now[:, None, :, :3], axis=-1) <= 1100
        moving = (speed >= 80) & (now[:, :, 5] > 0)
        run.append((in_range & allies & moving[:, None, :]).any(2))
    all_bits = np.stack(any_cue, axis=2)
    friend_bits = np.stack(friendly, axis=2)
    assert not (friend_bits & ~all_bits).any()
    return all_bits, friend_bits, np.stack(run, axis=2)


def radar(pre, h):
    """Estimate nearby friendly activity with ally motion alone."""
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    np.testing.assert_allclose(pose[pre, -1, :, :3], h[pre, -1, :, :3], atol=0.01)
    slots = np.arange(10)
    allies = 5 * (slots // 5)[:, None] + (slots[:, None] + np.arange(1, 5)) % 5
    activity = []
    for age in range(8):
        u = pose[pre, -1 - age]
        v = pose[pre, -2 - age]
        speed = np.linalg.norm(u[:, :, :2] - v[:, :, :2], axis=2) * 8
        pace = (speed >= 160) & (u[:, :, 5] > 0) & (v[:, :, 5] > 0)
        distance = np.linalg.norm(u[:, :, None, :3] - u[:, allies, :3], axis=-1)
        activity.append(((distance <= 1100) & pace[:, allies]).any(2))
    return np.stack(activity, axis=2)


def team(h, t):
    r, i = t["r"], t["i"]
    j = 5 * (i // 5)[:, None] + (i[:, None] + np.arange(1, 5)) % 5
    u = r[:, None]
    x = h[u, -1, j]
    old = h[u, -2, j]
    hp = x[:, :, 5]
    live = hp > 0
    me = h[r, -1, i, :3]
    near = np.exp(-np.linalg.norm(x[:, :, :3] - me[:, None], axis=2) / 650) * live
    closest = near.max(1)
    vel = (x[:, :, :2] - old[:, :, :2]) / 125
    speed = np.linalg.norm(vel, axis=2).clip(max=1.1) * live
    active = speed > 0.65
    own = (me[:, :2] - h[r, -2, i, :2]) / 125
    shared = np.sum(own[:, None, :] * vel, axis=-1).clip(-1, 1) * live
    shots = np.load(OUT / "fireclock-local.npz")["counts"][u, -2:, j].any(2)
    decline = h[u, -3, j, 5] > hp
    # A recently deceased ally's proximity is measured before loss.
    prior = np.exp(-np.linalg.norm(h[u, -3, j, :3] - h[r, -3, i, None, :3], axis=2) / 650)
    return np.c_[
        live.sum(1) / 4,
        closest,
        near.sum(1) / 2,
        (active * near).sum(1),
        active.sum(1) / 4,
        (shared * near).sum(1),
        speed.sum(1) / 4,
        decline.any(1),
        shots.any(1),
        (prior * decline).max(1),
        (prior * shots).max(1),
        (decline & ~live).any(1),
    ]


def assemble(d, h):
    t, x, base = features(d, h)
    r, i = t["r"], t["i"]
    quiet = ~(t["hit"] | t["fired"] | t["recent"])
    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    live = h[pre, -1, :, 5] > 0
    s, slot = np.where(live)
    np.testing.assert_array_equal(pre[s], r)
    np.testing.assert_array_equal(i, slot)
    peer = rotate(live)[s, i]
    foot = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    all_bits, friendly, run = messages(h, pre, foot)

    def half(bits):
        return bits.reshape(*bits.shape[:2], 4, 4).any(3)

    anonymous = half(all_bits)
    ally = half(friendly)
    coarse = anonymous & ~ally
    fine = half(all_bits & ~friendly)
    assert not (coarse & ~fine).any()
    approximate = anonymous & ~run
    np.testing.assert_array_equal(t["step"], anonymous[s, i, :2].any(1))
    a = coarse[s, i, :2]
    b = fine[s, i, :2]
    f = ally[s, i, :2]
    t.update(
        quiet=quiet,
        friendly=f.any(1),
        unexplained=a.any(1),
        new_unexplained=a[:, 0] & ~a[:, 1],
        fine_unexplained=b.any(1),
        overlap=(b & f).any(1),
    )
    clock = base["clock"]
    lookup = {value: j for j, value in enumerate(clock)}
    phase = np.array([lookup[col] for col in base["phase"]])
    personal = x[:, clock]
    del x

    def cue(v):
        first, earlier = v.T
        return np.c_[
            v,
            first & earlier,
            first * t["blind"],
            first * t["weapon"],
            first * t["open"],
            first * t["slow"],
            first * t["fired"],
            first * quiet,
            first * t["own_steps"],
            first * (d.seconds.to_numpy()[r] < 20),
            earlier * quiet,
        ]

    def reaction(j, at):
        y = h[r, at, j]
        prev = h[r, at - 1, j]
        old = h[r, at - 2, j]
        speed = np.linalg.norm(y[:, :2] - prev[:, :2], axis=1) / 125
        brake = np.linalg.norm(prev[:, :2] - old[:, :2], axis=1) / 125 - speed
        yaw = np.abs((y[:, 3] - prev[:, 3] + 180) % 360 - 180) / 90
        stance = y[:, 11]
        return b[:, 1, None] * np.c_[speed, brake, abs(brake), yaw, stance, speed < 0.2, yaw > 0.33]

    kin = team(h, t)
    pair = run[s, i, :2]
    # The resolution placebo rolls ally pulse times by two sub-bins
    # within each 32-tick block. The same pulses are available.
    pulse = all_bits[s, i, :8].reshape(len(r), 2, 4)
    known = friendly[s, i, :8].reshape(len(r), 2, 4)
    rolled = (pulse & ~np.roll(known, 2, axis=2)).any(2)
    quarter = (pulse.reshape(len(r), 2, 2, 2).any(3) & ~known.reshape(len(r), 2, 2, 2).any(3)).any(2)
    np.testing.assert_array_equal(b, pulse.sum(2) > known.sum(2))
    count = np.c_[pulse.sum(2), known.sum(2)]
    movement = radar(pre, h)[s, i].reshape(len(r), 2, 4)
    blocked = (pulse & ~movement).any(2)
    previous_motion = np.roll(movement, 2, axis=2)
    stale = (pulse & ~previous_motion).any(2)
    extended = known.reshape(len(r), 8).copy()
    extended[:, 1:] |= known.reshape(len(r), 8)[:, :-1]
    extended[:, :-1] |= known.reshape(len(r), 8)[:, 1:]
    unmatched = (pulse & ~extended.reshape(len(r), 2, 4)).any(2)
    # Retained pulse cadence without any ally emission or movement.
    busy = pulse.sum(2)
    t["occupied"] = busy.sum(1)
    t["friendly_bins"] = known.sum((1, 2))
    rich = np.c_[busy, busy >= 2, busy[:, 0] * quiet, busy[:, 0] * t["blind"], busy[:, 0] * t["weapon"]]
    t.update(wide_unexplained=unmatched.any(1), motion_unexplained=blocked.any(1))
    structure = np.c_[pulse.reshape(len(r), 8), known.reshape(len(r), 8)]
    blocks = dict(
        personal=personal,
        kin=kin,
        run=pair,
        friend=f,
        approx=cue(approximate[s, i, :2]),
        basic=cue(a),
        precise=cue(b),
        running=movement.sum(2),
        moving=cue(blocked),
        stale=cue(stale),
        wide=cue(unmatched),
        rhythm=rich,
        shifted=cue(rolled),
        quarter=cue(quarter),
        count=count,
        pulses=structure,
        lag=cue(fine[s, i, 2:]),
        wrong=cue(fine[s, peer, :2]),
        react=reaction(i, -1),
        before=reaction(i, -3),
        peer=reaction(peer, -1),
    )
    ids = {}
    start = 0
    for key, value in blocks.items():
        ids[key] = np.arange(start, start + value.shape[1])
        start += value.shape[1]

    def cols(group, *keys):
        return np.concatenate([group] + [ids[key] for key in keys])

    full = ids["personal"]
    team_cols = cols(phase, "kin", "run", "friend")
    raw = cols(full, "kin", "run", "friend")
    discount = cols(raw, "precise")
    forms = dict(
        clock=full,
        phase=phase,
        team=team_cols,
        raw=raw,
        motion=cols(full, "kin", "run", "approx"),
        kin=cols(full, "kin", "run"),
        basic=cols(raw, "basic"),
        discount=discount,
        wrong=cols(raw, "wrong"),
        lag=cols(raw, "lag"),
        react=cols(discount, "react"),
        solo=cols(full, "rhythm"),
        cadence=cols(full, "kin", "run", "rhythm", "running"),
        radar=cols(full, "kin", "run", "rhythm", "running", "moving"),
        stale=cols(full, "kin", "run", "rhythm", "running", "stale"),
        wide=cols(raw, "wide"),
        shifted=cols(raw, "shifted"),
        quarter=cols(raw, "quarter"),
        counts=cols(raw, "count"),
        pulses=cols(raw, "pulses"),
        before=cols(discount, "before"),
        peer=cols(discount, "peer"),
    )
    return t, np.column_stack(list(blocks.values())), forms


def paired(d, t, task, lag, pred):
    """Receiver contrasts among quiet teammates with equivalent coarse cues."""
    r = t["r"]
    slot = t["i"]
    unit = r * 2 + slot // 5
    groups = 2 * len(d)
    fine = t["fine_unexplained"]
    exposed = t["quiet"] & t["step"]
    # Both groups have at least one anonymous cue. In coarse, every
    # occupied half-second contains a friendly cue. Twin requires a
    # friendly and anonymous pulse in BOTH halves and no self-step.
    coarse = exposed & ~t["unexplained"]
    twin = coarse & ~t["old"] & ~t["new"] & ~t["own_steps"]
    y = (lag > 0) & (lag <= 128)
    rows = []
    for label, mask in dict(
        cue=exposed,
        coarse=coarse,
        initial=coarse,
        equal_occupied=coarse,
        equal_friendly=coarse,
        twin=twin,
        stable=coarse & ~t["own_steps"] & ~t["blind"] & t["weapon"],
        T=coarse & (slot < 5),
        CT=coarse & (slot >= 5),
    ).items():
        a = mask & fine
        b = mask & ~fine
        equal = label in ("equal_occupied", "equal_friendly")
        key = "occupied" if label == "equal_occupied" else "friendly_bins"
        unit_row = unit * 9 + t[key] if equal else unit
        mass = groups * 9 if equal else groups
        x = np.bincount(unit_row[a], minlength=mass)
        z = np.bincount(unit_row[b], minlength=mass)
        keep = np.flatnonzero((x > 0) & (z > 0))
        frame = keep // 9 if equal else keep
        if label == "initial":
            index = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[frame // 2] * 2 + frame % 2
            sorted_order = np.argsort(d.seconds.to_numpy()[frame // 2], kind="stable")
            keep = keep[sorted_order[np.unique(index[sorted_order], return_index=True)[1]]]
            frame = keep
        if len(keep) < 50:
            continue

        def means(v, a=a, b=b, x=x, z=z, keep=keep, unit=unit_row, groups=mass):
            left = np.bincount(unit[a], v[a], minlength=groups)[keep] / x[keep]
            right = np.bincount(unit[b], v[b], minlength=groups)[keep] / z[keep]
            return left, right

        compare = bootstrap(d, frame // 2)
        for name, outcome in (("paired", y), ("delayed", y & (lag >= 64))):
            lft, rgt = means(outcome)
            rows.append(
                dict(
                    target=task,
                    score=name,
                    scope=label,
                    model="observed",
                    n=len(keep),
                    rate=lft.mean(),
                    old=rgt.mean(),
                    **compare(lft - rgt),
                )
            )
        for key in ("clock", "solo", "raw", "radar", "counts", "discount"):
            lft, rgt = means(pred[key])
            a0, b0 = means(y)
            rows.append(
                dict(
                    target=task,
                    score="residual",
                    scope=label,
                    model=key,
                    n=len(keep),
                    rate=(a0 - b0).mean(),
                    estimate=(lft - rgt).mean(),
                    **compare((a0 - b0) - (lft - rgt)),
                )
            )
    return rows


def evaluate(d, t, y, task, lag, pred):
    r, i = t["r"], t["i"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    unit = seq * 10 + i
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")

    def first(mask):
        candidate = order[mask[order]]
        keep = candidate[np.unique(unit[candidate], return_index=True)[1]]
        return np.isin(np.arange(len(r)), keep)

    tests = [
        ("clock", "phase"),
        ("team", "phase"),
        ("raw", "team"),
        ("raw", "clock"),
        ("motion", "kin"),
        ("solo", "clock"),
        ("radar", "cadence"),
        ("radar", "stale"),
        ("radar", "motion"),
        ("discount", "radar"),
        ("discount", "wide"),
        ("wide", "raw"),
        ("raw", "kin"),
        ("basic", "raw"),
        ("discount", "basic"),
        ("discount", "clock"),
        ("discount", "team"),
        ("discount", "raw"),
        ("discount", "motion"),
        ("discount", "wrong"),
        ("discount", "lag"),
        ("discount", "quarter"),
        ("discount", "shifted"),
        ("discount", "counts"),
        ("discount", "pulses"),
        ("react", "discount"),
        ("react", "peer"),
        ("react", "before"),
    ]
    quiet = t["quiet"]
    fine = t["fine_unexplained"]
    scopes = dict(
        all=r >= 0,
        quiet=quiet,
        first=first(quiet),
        visible=t["seen"],
        silent=quiet & ~t["step"],
        cue=quiet & t["step"],
        matched=quiet & t["step"] & ~fine,
        unmatched=quiet & fine,
        stricter=quiet & t["wide_unexplained"],
        radar=quiet & t["motion_unexplained"],
        mixed=quiet & fine & ~t["unexplained"],
        team=quiet & t["friendly"],
        no_own=quiet & ~t["own_steps"],
        ready=quiet & t["weapon"] & ~t["blind"],
        blind=quiet & t["blind"],
        new=quiet & t["new_unexplained"],
        T=quiet & (i < 5),
        CT=quiet & (i >= 5),
        different=quiet & t["other"],
    )
    rows = []
    for name, m in scopes.items():
        compare = bootstrap(d, r[m])
        for model, ref in tests:
            if name not in ("all", "quiet", "first") and not (model == "discount" and ref in ("raw", "wrong", "clock")):
                continue
            p = pred[model][m]
            q = pred[ref][m]
            loss = (p - y[m]) ** 2
            base = (q - y[m]) ** 2
            rows.append(
                dict(
                    target=task,
                    score="brier",
                    scope=name,
                    n=m.sum(),
                    events=y[m].sum(),
                    rate=y[m].mean(),
                    estimate=p.mean(),
                    old=q.mean(),
                    model=model,
                    ref=ref,
                    brier=loss.mean(),
                    base=base.mean(),
                    **compare(base - loss),
                )
            )
    for name in ("all", "quiet"):
        valid = scopes[name]
        eligible = len(np.unique(unit[valid]))
        for key in ("clock", "team", "raw", "motion", "discount", "react", "radar", "solo"):
            for threshold in (0.10, 0.20, 0.40) if name == "all" else (0.05, 0.10, 0.20):
                calls = first(valid & (pred[key] >= threshold))
                if not calls.any():
                    continue
                hits = calls & y
                rows.append(
                    dict(
                        target=task,
                        score="alert",
                        scope=name,
                        model=key,
                        threshold=threshold,
                        n=calls.sum(),
                        events=hits.sum(),
                        rate=y[calls].mean(),
                        estimate=pred[key][calls].mean(),
                        eligible=eligible,
                        false=calls.sum() - hits.sum(),
                        lead=(hits & (lag >= 64)).sum(),
                        median=np.median(lag[hits]) / 64 if hits.any() else np.nan,
                        series=d.series.iloc[r[calls]].nunique(),
                    )
                )
    return rows + paired(d, t, task, lag, pred)


def main():
    d, h = development()[:2]
    t, x, forms = assemble(d, h)
    rows = []
    scores = {}
    for task, lag in targets(t).items():
        y = (lag > 0) & (lag <= 128)
        pred = ridge(d, t["r"], x, y, forms)
        rows.extend(evaluate(d, t, y, task, lag, pred))
        scores.update(
            {
                task + "_" + key: p
                for key, p in pred.items()
                if key in ("clock", "team", "raw", "discount", "react", "motion", "radar", "solo")
            }
        )
        print(task, len(y), y.sum(), flush=True)
    np.savez_compressed(OUT / "shoreview-local.npz", **scores, **t)
    pd.DataFrame(rows).to_csv(OUT / "shoreview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
