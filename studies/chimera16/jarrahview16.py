"""Exact-tick anonymous step cadence at quiet preplant 5v5 development pauses.

Primary set before fitting: Brier gain for cadence over counts on harm.
Use Iroko eligible rows, controls, labels and held-out scheme. Full HP,
no personal discharge since freeze, no potential enemy sight at 0, .5 or
1s ago and no HP decline in that interval. Friendly/shared information is
assumed, including step reports. Pulse equals any demo step within reported
radius at a tick, excluding 125ms bins with friendly emissions in range.
8Hz interpolated receiver pose. No emitter metadata enters predictors.
Replays do not establish perception or communication. Missing pulse
messages score zero. At 64 Hz, harm means personal gun HP exchange in
ticks 64..320 with no earlier personal gunfire, opposing damage, kill
or death. Early activity counts as failure, all eligible clocks scored.
Risk adds timely personal firearm discharges. Frag means an opposing kill
before death, Lost any death, both with same 1s lead. Won is eventual
victory with no lead gate. Incoming/outgoing use strict first firearm HP
direction. Clipped ridge excludes both teams, event and map. Positive
Brier gains favor the named model. Conditional 95% series resampling
intervals on held scores are pointwise, exploratory beyond the primary.

Counts adds own occupied ticks and mean team peer occupancy in each 0.5s
of the last second to Iroko personal. Pattern adds recency, span, counts
of short, medium and long intervals and last-three regularity. Sync uses
overlap with teammates on exact ticks. Cadence adds pattern and sync.
Jitter shuffles the player within each eighth-second preserving occupied
ticks per bin. Stale uses the preceding second. Wrong uses the next ally
cyclically. Shifted rolls other reports eight ticks within the second.
Pulse overlap never requires matching emitters. Allquiet requires all
five allies including the player to meet entry criteria.

Calls choose earliest threshold crossing per round. Alert chooses first
per side-round. Highest score then lowest slot resolves same-clock ties.
Gain here is observed minus predicted. Among hits, lead and first are
median seconds to label and to first activity, second2 counts labels
>=2s. Also_lost counts clean-lead deaths, both counts clean-lead kills
followed by death. Wins includes misses. Printed examples are selected
illustrations indexed as in Northview.

Turn anchors on an anonymous step at age 32..63 after 32 clear ticks.
Compare within observer to the teammate potentially sharing that tick
or eighth-second vs a different teammate without that report. Pick the
pair minimizing pre-cue aim-error difference /30 plus spacing difference
/600, matched requires each term <1. Freeze positions and allied
headings at last 8Hz pose strictly before cue. Aim measures yaw error
reduction toward a point 800 units ahead of ally in XY, body toward the
ally, advance XY movement projected toward that point. Use 375ms
before and after excluding the straddling 125ms. Shift subtracts before
and pretrend compares before against the preceding 375ms. Response
compares fractions of allies shooting between step and pause, or an
equal preceding interval. Exclude same-tick shots. Near means <600
units, post32/pre32 use equal 32-tick windows, shift32 is difference.
These retrospective associations condition on quiet through the pause.

Fresh refits only these onset clocks. Status adds shared pulse counts,
friendly shot history, shared geometry and current alignment plus motion
toward all allies. After adds post-pulse motion toward shared teammates,
prior substitutes before and wrong rotates teammate assignment. Coarse
uses 125ms occupancy. Outcomes always start after the decision pause.

Partner takes one eligible reporter with the latest potential step per
team-pause, lowest slot on ties, and scores each other eligible player.
Require >=3 eligible including reporter and a pulse within a second.
Reverse breaks ties the other way, random picks a seeded reporter,
every also scores the reporter when another can report. Base includes
Iroko shared, friendly geometry, report timing and volume. Personal
adds own binned pulses. Report adds shared pulses interacted with
proximity, motion and alignment to base, Share adds them to Personal.
Simple adds only shared latest tick flag. Shift rolls reporter times
by 8 ticks, wrong substitutes a third teammate's pulse pattern for the
candidate. Bin uses 125ms windows. Joint vs rich adds shared features to
Personal plus own pattern and tick counts. Fire requires a personal gun
discharge after clean lead. Pair compares co-recipients and other players
at mixed team clocks equally, gain subtracts predicted gap from observed.
Choice picks one candidate per team-clock or earliest per side-round,
gain compares capture rate. Sensitivity drops individual maps or series
(low/high are extrema), or gives equal votes per side-round over all
or just first opportunities. Strong sensitivity to reporter selection
limits interpretation. No private enemy geometry or actual sound labels
enter forecasts beyond estimated anonymous cues and visibility flags.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from irokoview16 import build
from northview16 import first_call
from rotateroute16 import bootstrap
from tideview16 import check, render


def pulses(d, h, t):
    r, j = t["r"], t["j"]
    pre = np.unique(r)
    names = [OUT / "tideview_local" / f"{s}_{m}.npz" for s, m in d.groupby(["series", "demo"]).indices]
    assert len(names) == 83
    raw = np.vstack([np.load(path)["rows"] for path in names])
    rows, last, _ = check(raw, d, pre)
    full, friend, _ = render(h, pre, rows, last, True)
    assert full.shape == (len(pre) * 10, 128)
    # Preserve individual occupied ticks only in bins free of friendly sound.
    grain = full & ~friend.reshape(-1, 16, 8).any(2).repeat(8, axis=1)
    signal = grain.reshape(-1, 10, 128)
    slots = (j[:, None] // 5) * 5 + (j[:, None] + np.arange(5)) % 5
    return signal[np.searchsorted(pre, r)[:, None], slots]


def profile(b):
    n = len(b)
    count = b.sum(1)
    age = b.argmax(1)
    latest = np.where(count > 0, 1.0 - age / 64, 0.0)
    span = (63 - b[:, ::-1].argmax(1) - age).clip(min=0) / 64
    span[count == 0] = 0
    i, k = np.where(b)
    same = np.diff(i) == 0
    g = i[1:][same]
    gaps = np.diff(k)[same]
    short = np.bincount(g[gaps < 10], minlength=n)
    medium = np.bincount(g[(gaps >= 10) & (gaps < 26)], minlength=n)
    long = np.bincount(g[gaps >= 26], minlength=n)
    # Exact age differences between the latest three pulses.
    at = np.flatnonzero(np.r_[True, np.diff(i) != 0])
    difference = np.zeros(n)
    repeat = count >= 3
    anchor = at[count[i[at]] >= 3]
    difference[repeat] = abs(k[anchor + 2] - 2 * k[anchor + 1] + k[anchor])
    return np.c_[
        latest,
        span,
        b[:, :8].any(1),
        b[:, :16].any(1),
        count >= 2,
        count >= 3,
        short,
        medium,
        long,
        short > 0,
        repeat & (difference <= 2),
        latest * span,
    ]


def synchrony(b, other):
    both = other.astype(int) * b
    solo = (other == 0) & b
    shared = both > 0
    return np.c_[
        both.sum(1) / 4,
        both.max(1) / 4,
        shared.sum(1),
        shared.any(1),
        solo.sum(1),
        solo.any(1),
        solo[:, :16].any(1),
        shared[:, :16].any(1),
        ((both >= 2).sum(1) > 0),
        (shared[:, :32].any(1) & solo[:, 32:].any(1)),
    ]


def model(d, t, x, f, signal, y):
    r = t["r"]
    b = signal[:, 0, :64]
    others = signal[:, 1:, :64].sum(1)
    previous = signal[:, 0, 64:]
    peer = signal[:, 1, :64]
    counts = np.c_[b.reshape(-1, 2, 32).sum(2), others.reshape(-1, 2, 32).sum(2) / 4]
    # Within-bin permutation for the focal listener. Preserves all their
    # counts and occupied eighth-seconds while disrupting exact alignment.
    rng = np.random.default_rng(16)
    jitter = np.take_along_axis(b.reshape(-1, 8, 8), rng.random((len(b), 8, 8)).argsort(2), axis=2).reshape(-1, 64)
    blocks = dict(
        personal=x[:, f["personal"]] * 2,
        counts=counts,
        pattern=profile(b),
        sync=synchrony(b, others),
        jitter=np.c_[profile(jitter), synchrony(jitter, others)],
        stale=np.c_[profile(previous), synchrony(previous, signal[:, 1:, 64:].sum(1))],
        wrong=np.c_[profile(peer), synchrony(peer, others + b - peer)],
        shifted=synchrony(b, np.roll(others, 8, axis=1)),
    )
    begin = 0
    cols = {}
    for name, block in blocks.items():
        cols[name] = np.arange(begin, begin + block.shape[1])
        begin += block.shape[1]
    personal = cols["personal"]
    raw = np.r_[personal, cols["counts"]]
    pattern = np.r_[raw, cols["pattern"]]
    forms = dict(
        personal=personal,
        counts=raw,
        pattern=pattern,
        sync=np.r_[raw, cols["sync"]],
        cadence=np.r_[pattern, cols["sync"]],
        jitter=np.r_[raw, cols["jitter"]],
        stale=np.r_[raw, cols["stale"]],
        wrong=np.r_[raw, cols["wrong"]],
        shifted=np.r_[pattern, cols["shifted"]],
    )
    z = np.column_stack(list(blocks.values())).astype(float) / 2
    assert np.isfinite(z).all()
    scores = fit(d, r, z, np.column_stack(list(y.values())), forms)
    return scores


def evaluate(d, t, u, signal, y, p, rows):
    r, j = t["r"], t["j"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    side = r * 2 + j // 5
    b = signal[:, 0, :64]
    share = (b & signal[:, 1:, :64].any(1)).any(1)
    count = b.sum(1)
    for scope, ok in dict(
        all=r >= 0,
        any=count > 0,
        repeated=count >= 2,
        shared=share,
        solo=(count > 0) & ~share,
        allquiet=np.bincount(side)[side] == 5,
    ).items():
        ci = bootstrap(d, r[ok])
        for col, (key, label) in enumerate(y.items()):
            if scope != "all" and key not in ("harm", "won"):
                continue
            err = {name: (a[ok, col] - label[ok]) ** 2 for name, a in p.items()}
            for name, ref in [
                ("counts", "personal"),
                ("cadence", "counts"),
                ("cadence", "personal"),
                ("cadence", "jitter"),
                ("cadence", "wrong"),
                ("cadence", "stale"),
                ("cadence", "pattern"),
                ("cadence", "shifted"),
                ("pattern", "counts"),
                ("sync", "counts"),
            ]:
                if scope != "all" and name != "cadence":
                    continue
                rows.append(
                    dict(
                        test="brier",
                        scope=scope,
                        task=key,
                        model=name,
                        ref=ref,
                        n=ok.sum(),
                        events=label[ok].sum(),
                        rate=label[ok].mean(),
                        estimate=p[name][ok, col].mean(),
                        loss=err[name].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )
    for name in ["personal", "counts", "cadence", "wrong", "jitter"]:
        q = p[name][:, 0]
        for cut in [0.15, 0.2, 0.25, 0.30]:
            ix = first_call(t, seq, q >= cut, q)
            label = y["harm"][ix]
            valid = ix[label]
            lead = np.minimum(u["lag"], u["outgoing"])[valid]
            rows.append(
                dict(
                    test="calls",
                    scope="round",
                    task="harm",
                    model=name,
                    n=len(ix),
                    events=label.sum(),
                    cut=cut,
                    rate=label.mean(),
                    estimate=q[ix].mean(),
                    too_soon=(u["allfirst"][ix] < 64).sum(),
                    false=(~label).sum(),
                    lead=np.median(lead) / 64,
                    first=np.median(u["allfirst"][valid]) / 64,
                    second2=(lead >= 128).sum(),
                    wins=y["won"][ix].mean(),
                    **bootstrap(d, r[ix])(label - q[ix]),
                )
            )
            if cut == 0.25 and name == "cadence":
                for hit in [True, False]:
                    chosen = ix[label == hit]
                    for z in chosen[np.argsort(-q[chosen])[:2]]:
                        print(
                            t["idx"][z],
                            r[z],
                            j[z],
                            np.flatnonzero(b[z]),
                            q[z],
                            u["allfirst"][z],
                            u["lag"][z],
                            u["outgoing"][z],
                            u["death"][z],
                            y["won"][z],
                        )


def reaction(d, t, signal, y, rows, x, f):
    # First eligible pulse age 32..63 following a clear preceding half-second.
    # Anchor to first qualifying pulse in time, never a future cue.
    b = signal[:, 0]
    windows = np.lib.stride_tricks.sliding_window_view(b, 33, axis=1)[:, 32:64]
    fresh = windows[:, :, 0] & ~windows[:, :, 1:].any(2)
    ix = np.flatnonzero(fresh.any(1))
    ages = 63 - fresh[ix, ::-1].argmax(1)
    r, j = t["r"][ix], t["j"][ix]
    peers = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    assert b[ix, ages].all()
    shared = signal[ix[:, None], np.arange(1, 5), ages[:, None]]
    broad = signal[ix, 1:].reshape(-1, 4, 16, 8).any(3)[np.arange(len(ix)), :, ages // 8]
    assert not (shared & ~broad).any()
    end = 16 - ages // 8
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    q = poses[r, end - 1, j]
    friends = poses[r[:, None], end[:, None] - 1, peers]
    obs = poses[r[:, None], end[:, None] + np.arange(-7, 5), j[:, None]]
    assert (obs[:, :, 5] > 0).all()
    diff = friends[:, :, :2] - q[:, None, :2]
    gap = np.linalg.norm(diff, axis=-1)
    radians = np.deg2rad(friends[:, :, 3])
    fan = diff + 800 * np.stack([np.cos(radians), np.sin(radians)], axis=2)
    headings = np.rad2deg(np.arctan2(fan[:, :, 1], fan[:, :, 0]))
    bearing = np.rad2deg(np.arctan2(diff[:, :, 1], diff[:, :, 0]))
    distance = np.linalg.norm(fan, axis=2)

    def aim(yaw, theta):
        return np.abs((yaw[:, None] - theta + 180) % 360 - 180)

    initial = aim(q[:, 3], headings)

    def interval(start, end):
        a, c = obs[:, start], obs[:, end]
        turn = aim(a[:, 3], headings) - aim(c[:, 3], headings)
        toward = aim(a[:, 3], bearing) - aim(c[:, 3], bearing)
        motion = c[:, :2] - a[:, :2]
        step = (motion[:, None] * fan).sum(2) / distance.clip(min=1)
        return dict(aim=turn, body=toward, advance=step)

    # 3 increments in each interval. Skip the straddling interval.
    pre = interval(0, 3)
    before = interval(3, 6)
    after = interval(7, 10)

    def interval_delta(later, earlier):
        return {k: later[k] - earlier[k] for k in later}

    phases = dict(
        pre=pre, before=before, after=after, shift=interval_delta(after, before), pretrend=interval_delta(before, pre)
    )

    def match(name, same):
        # Pair one shared and one unshared ally at similar pre-cue
        # angular error and separation. At most one pair per observer.
        dtheta = np.abs(initial[:, :, None] - initial[:, None, :])
        dgap = np.abs(gap[:, :, None] - gap[:, None, :])
        obj = dtheta / 30 + dgap / 600
        allowed = same[:, :, None] & ~same[:, None, :]
        z = np.where(allowed, obj, np.inf).reshape(len(r), -1).argmin(1)
        left, right = z // 4, z % 4
        keep = allowed.any((1, 2))
        match = keep & (dtheta[np.arange(len(r)), left, right] < 30) & (dgap[np.arange(len(r)), left, right] < 600)
        for scope, flag in [("all", keep), ("matched", match)]:
            if flag.sum() < 20:
                continue
            ci = bootstrap(d, r[flag])
            for phase, values in phases.items():
                for key, arr in values.items():
                    a = arr[flag, left[flag]]
                    c = arr[flag, right[flag]]
                    rows.append(
                        dict(
                            test="turn",
                            scope=scope,
                            task=key,
                            model=name,
                            ref=phase,
                            n=len(a),
                            rate=a.mean(),
                            baseline=c.mean(),
                            **ci(a - c),
                        )
                    )

    match("simultaneous", shared)
    match("bin", broad)
    search = actualfire(d, r, peers)
    fired = search(0) > search(ages[:, None])
    before_shot = search(ages[:, None] + 1) > search(ages[:, None] + 1 + ages[:, None])
    later = search(ages[:, None] - 32) > search(ages[:, None])
    prior = search(ages[:, None] + 1) > search(ages[:, None] + 33)
    for name, same in [("shared", shared), ("bin", broad)]:
        ok = same.any(1) & ~same.all(1)
        ci = bootstrap(d, r[ok])
        for phase, mask in [
            ("fired", fired),
            ("prior", before_shot),
            ("near", gap < 600),
            ("post32", later),
            ("pre32", prior),
            ("shift32", later * 1.0 - prior),
        ]:
            left = (mask * same).sum(1)[ok] / same.sum(1)[ok]
            right = (mask * ~same).sum(1)[ok] / (~same).sum(1)[ok]
            rows.append(
                dict(
                    test="response",
                    scope=phase,
                    task="friend",
                    model=name,
                    n=len(left),
                    rate=left.mean(),
                    baseline=right.mean(),
                    **ci(left - right),
                )
            )

    # Prospective forecasts at original North pause. Freeze every ally aim
    # ray from before the cue and score alignment only when shared.
    def aggregate(value, s):
        weight = np.exp(-gap / 800) * s
        out = weight * value
        return np.c_[out.sum(1), out.max(1), out.min(1)]

    def feature(v, s):
        return np.column_stack([aggregate(a, s) / k for a, k in zip(v.values(), [45, 45, 75], strict=True)])

    current = aim(poses[r, -1, j, 3], headings)
    status = np.c_[
        ages / 64,
        shared.sum(1),
        fired.sum(1),
        before_shot.sum(1),
        (shared & fired).sum(1),
        aggregate(1 - initial / 180, shared),
        aggregate(1 - current / 180, shared),
        aggregate(np.ones_like(gap), shared),
        feature(after, np.ones_like(shared)),
    ]
    blocks = dict(
        base=x[ix][:, f["personal"]] * 2,
        status=status,
        after=feature(after, shared),
        wrong=feature(after, np.roll(shared, 1, axis=1)),
        prior=feature(before, shared),
        coarse=feature(after, broad),
    )
    pos = 0
    cols = {}
    for k, matrix in blocks.items():
        cols[k] = np.arange(pos, pos + matrix.shape[1])
        pos += matrix.shape[1]
    forms = {"base": cols["base"], "status": np.r_[cols["base"], cols["status"]]}
    for key in ["after", "wrong", "prior", "coarse"]:
        forms[key] = np.r_[forms["status"], cols[key]]
    design = np.column_stack(list(blocks.values())).astype(float) / 2
    p = fit(d, r, design, np.column_stack(list(y.values()))[ix], forms)
    ci = bootstrap(d, r)
    for col, (key, target) in enumerate(y.items()):
        for name, ref in [
            ("status", "base"),
            ("after", "status"),
            ("after", "wrong"),
            ("after", "prior"),
            ("after", "coarse"),
        ]:
            err = (p[name][:, col] - target[ix]) ** 2
            alt = (p[ref][:, col] - target[ix]) ** 2
            rows.append(
                dict(
                    test="fresh",
                    scope="all",
                    task=key,
                    model=name,
                    ref=ref,
                    n=len(ix),
                    events=target[ix].sum(),
                    rate=target[ix].mean(),
                    estimate=p[name][:, col].mean(),
                    loss=err.mean(),
                    baseline=alt.mean(),
                    **ci(alt - err),
                )
            )


def actualfire(d, r, j):
    from groveview16 import clock

    log = np.load(OUT / "popfire-local.npz")["events"]
    row, when, a, _, gun, kind, _ = log.T
    valid = (a >= 0) & (gun == 1) & (kind == 2)
    go = np.sort((10 * row[valid] + a[valid]) * 100000000 + when[valid])
    start = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        start[ix] = ix.min()
    now = (10 * start[r, None] + j) * 100000000 + clock(d)[r, None]

    def search(age):
        return np.searchsorted(go, now - age, side="right")

    assert np.all(
        search(0) - search(128)
        == np.load(OUT / "fireclock-local.npz")["counts"][r].sum(1)[np.arange(len(r))[:, None], j]
    )
    return search


def partner(d, t, u, signal, y, rows, x, f, mode="all"):
    # One reporting observer per eligible team at the current pause.
    # Selection uses only own prior pulses, breaking ties by slot.
    r, j = t["r"], t["j"]
    side = r * 2 + j // 5
    hot = np.flatnonzero(signal[:, 0, :64].any(1) & (np.bincount(side)[side] >= 3))
    latest = signal[:, 0, :64].argmax(1)
    priority = -j[hot] if mode == "reverse" else j[hot]
    rank = np.random.default_rng(76).random(len(hot)) if mode == "random" else latest[hot]
    order = hot[np.lexsort((priority, rank, side[hot]))]
    _, ix = np.unique(side[order], return_index=True)
    leader = order[ix]
    lookup = np.full(2 * len(d), -1)
    lookup[side[leader]] = leader
    actor = lookup[side]
    valid = np.flatnonzero((actor >= 0) & (actor != np.arange(len(actor))))
    if mode == "every":
        # Also predict each default sender where another teammate can
        # supply a report. Assign the runner-up instead of self.
        same = side[order[1:]] == side[order[:-1]]
        ids = np.flatnonzero(same & (actor[order[:-1]] == order[:-1]))
        actor[order[ids]] = order[ids + 1]
        valid = np.flatnonzero((actor >= 0) & (actor != np.arange(len(actor))))
    lead = actor[valid]
    rr = r[valid]
    jj = j[valid]
    g = side[valid]
    stamp = latest[lead]
    own = signal[valid, 0, :64]
    sender = signal[lead, 0, :64]
    shifted = np.roll(sender, 8, axis=1)
    j0 = j[lead]
    peer = signal[valid, np.where(j0 == jj // 5 * 5 + (jj + 1) % 5, 2, 1), :64]
    same = own[np.arange(len(own)), stamp]
    bins = own.reshape(-1, 8, 8).any(2)[np.arange(len(own)), stamp // 8]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    a = pose[rr, -1, jj]
    b = pose[rr, -1, j0]
    old = pose[rr, -5, jj]
    old_b = pose[rr, -5, j0]

    def angle(p, q):
        delta = q[:, :2] - p[:, :2]
        return np.cos(np.arctan2(delta[:, 1], delta[:, 0]) - np.deg2rad(p[:, 3]))

    gap = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    change = gap - np.linalg.norm(old[:, :3] - old_b[:, :3], axis=1)
    near = np.exp(-gap / 600)
    posefeat = np.c_[
        near,
        gap < 300,
        change / 125,
        angle(a, b),
        angle(b, a),
        angle(old, old_b),
        angle(old_b, old),
        np.cos(np.deg2rad(a[:, 3] - b[:, 3])),
        sender.sum(1) / 4,
        stamp / 64,
    ]

    def combo(self, who, age):
        together = self & who
        sync = self[np.arange(len(self)), age]
        return np.c_[
            sync,
            sync * near,
            together.sum(1),
            together.any(1),
            sync * (gap < 300),
            sync * angle(a, b),
            sync * change / 125,
        ]

    pulse_counts = own.reshape(-1, 2, 32).sum(2)
    fine = np.c_[pulse_counts, profile(own)]
    blocks = dict(
        simple=same[:, None],
        fine=fine,
        roster=x[valid][:, f["shared"]] * 2,
        pose=posefeat,
        personal=x[valid][:, np.setdiff1d(f["personal"], f["shared"])] * 2,
        share=combo(own, sender, stamp),
        wrong=combo(peer, sender, stamp),
        shift=combo(own, shifted, (stamp + 8) % 64),
        bin=combo(own.reshape(-1, 8, 8).any(2), sender.reshape(-1, 8, 8).any(2), stamp // 8),
    )
    cols = {}
    m = 0
    for k, z in blocks.items():
        cols[k] = np.arange(m, m + z.shape[1])
        m += z.shape[1]
    base = np.r_[cols["roster"], cols["pose"]]
    personal = np.r_[base, cols["personal"]]
    rich = np.r_[personal, cols["fine"]]
    forms = dict(
        base=base, personal=personal, report=np.r_[base, cols["share"]], rich=rich, joint=np.r_[rich, cols["share"]]
    )
    for k in ["share", "wrong", "shift", "bin", "simple"]:
        forms[k] = np.r_[personal, cols[k]]
    acted = (u["fire"][valid] <= 320) & (u["allfirst"][valid] >= 64)
    label = dict(harm=y["harm"][valid], fire=acted, frag=y["frag"][valid], lost=y["lost"][valid], won=y["won"][valid])
    z = np.column_stack(list(blocks.values())).astype(float) / 2
    p = fit(d, rr, z, np.column_stack(list(label.values())), forms)
    if mode == "all":
        audit(d, t, u, valid, lead, p, label, rows)
    ci = bootstrap(d, rr)
    for col, (key, outcome) in enumerate(label.items()):
        for name, ref in [
            ("personal", "base"),
            ("report", "base"),
            ("share", "personal"),
            ("share", "wrong"),
            ("share", "shift"),
            ("share", "bin"),
            ("joint", "rich"),
            ("simple", "personal"),
            ("share", "simple"),
        ]:
            if mode != "all" and (key not in ["harm", "frag"] or ref not in ["personal", "wrong", "bin"]):
                continue
            loss = (outcome - p[name][:, col]) ** 2
            other = (outcome - p[ref][:, col]) ** 2
            rows.append(
                dict(
                    test="partner",
                    scope=mode,
                    model=name,
                    ref=ref,
                    task=key,
                    n=len(valid),
                    events=outcome.sum(),
                    rate=outcome.mean(),
                    estimate=p[name][:, col].mean(),
                    loss=loss.mean(),
                    baseline=other.mean(),
                    **ci(other - loss),
                )
            )
        if mode != "all" or key not in ("harm", "fire", "frag", "lost"):
            continue
        _, index, groups = np.unique(g, return_index=True, return_inverse=True)
        n = np.bincount(groups)
        for k, z in [("share", same), ("bin", bins)]:
            cnt = np.bincount(groups, z)
            both = (cnt > 0) & (cnt < n)

            def gap_in(a, z=z, cnt=cnt, both=both, groups=groups, n=n):
                return (
                    np.bincount(groups, a * z)[both] / cnt[both],
                    np.bincount(groups, a * ~z)[both] / (n[both] - cnt[both]),
                )

            c1, c2 = gap_in(outcome)
            for name in ["base", "personal", "share"]:
                m1, m2 = gap_in(p[name][:, col])
                rows.append(
                    dict(
                        test="pair",
                        scope=k,
                        model=name,
                        task=key,
                        n=both.sum(),
                        rate=c1.mean(),
                        baseline=c2.mean(),
                        estimate=(m1 - m2).mean(),
                        **bootstrap(d, rr[index[both]])(c1 - c2 - m1 + m2),
                    )
                )
        seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[rr] * 2 + jj // 5
        for name in ["base", "personal", "report", "share", "shift"]:
            q = p[name][:, col]
            history = {"r": rr, "j": jj}
            for unit, code in [("each", g), ("first", seq)]:
                chosen = first_call(history, code, rr >= 0, q)
                ref = first_call(history, code, rr >= 0, p["base"][:, col])
                hit = chosen[outcome[chosen]]
                delay = dict(
                    fire=u["fire"], frag=u["kill_lag"], lost=u["death"], harm=np.minimum(u["lag"], u["outgoing"])
                )[key]
                rows.append(
                    dict(
                        test="choice",
                        scope=unit,
                        task=key,
                        model=name,
                        ref="base",
                        n=len(chosen),
                        events=outcome[chosen].sum(),
                        rate=outcome[chosen].mean(),
                        estimate=q[chosen].mean(),
                        baseline=outcome[ref].mean(),
                        lead=np.median(delay[valid[hit]]) / 64,
                        second2=(delay[valid[hit]] >= 128).sum(),
                        **bootstrap(d, rr[chosen])(outcome[chosen] * 1.0 - outcome[ref]),
                    )
                )


def audit(d, t, u, valid, lead, p, label, rows):
    r = t["r"][valid]
    j = t["j"][valid]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 2 + j // 5
    y = label["frag"]
    score = list(label).index("frag")
    a = p["share"][:, score]
    b = p["personal"][:, score]
    gain = (b - y) ** 2 - (a - y) ** 2
    _, g = np.unique(seq, return_inverse=True)
    w = 1 / np.bincount(g)[g]
    for name, group in [("series", d.series.to_numpy()[r]), ("map", d["map"].to_numpy()[r])]:
        _, m = np.unique(group, return_inverse=True)
        rate = (gain.sum() - np.bincount(m, gain)) / (len(gain) - np.bincount(m))
        rows.append(
            dict(
                test="sensitivity",
                scope=name,
                task="frag",
                model="share",
                ref="personal",
                n=len(rate),
                gain=gain.mean(),
                low=rate.min(),
                high=rate.max(),
                improved=(rate > 0).sum(),
            )
        )
    # Equal weight per side-round and first eligible clock.
    first = np.full(g.max() + 1, len(d))
    np.minimum.at(first, g, r)
    for name, weight in [("round", w), ("first", 1.0 * (r == first[g]))]:
        mass = np.bincount(g, weight)
        by = np.bincount(g, weight * gain) / mass
        rows.append(
            dict(
                test="sensitivity",
                scope=name,
                task="frag",
                model="share",
                ref="personal",
                n=len(by),
                **bootstrap(d, first)(by),
            )
        )
    for task, thresholds in [("frag", [0.05, 0.10]), ("harm", [0.15, 0.2])]:
        for name in ["personal", "share", "bin", "rich", "joint"]:
            q = p[name][:, list(label).index(task)]
            for cut in thresholds:
                i = first_call({"r": r, "j": j}, seq, q >= cut, q)
                if len(i) < 15:
                    continue
                idx = valid[i]
                out = label[task][i]
                target = idx[out]
                lag = u["kill_lag"] if task == "frag" else np.minimum(u["lag"], u["outgoing"])
                rows.append(
                    dict(
                        test="alert",
                        scope="team_round",
                        task=task,
                        model=name,
                        cut=cut,
                        n=len(i),
                        events=out.sum(),
                        rate=out.mean(),
                        estimate=q[i].mean(),
                        false=(~out).sum(),
                        lead=np.median(lag[target]) / 64 if len(target) else np.nan,
                        first=np.median(u["allfirst"][target]) / 64 if len(target) else np.nan,
                        second2=(lag[target] >= 128).sum(),
                        too_soon=(u["allfirst"][idx] < 64).sum(),
                        wins=label["won"][i].mean(),
                        also_lost=label["lost"][i].sum(),
                        both=(label["lost"][i] & label["frag"][i]).sum(),
                        **bootstrap(d, r[i])(out - q[i]),
                    )
                )
                if task == "frag" and name == "share" and cut == 0.10:
                    for ok in [True, False]:
                        group = i[out == ok]
                        if len(group):
                            z = group[np.argmax(q[group])]
                            print(
                                "frag",
                                t["idx"][valid[z]],
                                r[z],
                                j[z],
                                t["j"][lead[z]],
                                q[z],
                                u["allfirst"][valid[z]],
                                u["kill_lag"][valid[z]],
                                u["death"][valid[z]],
                                label["won"][z],
                            )


def run():
    d, h = development()[:2]
    t, u, x, f, y = build(d, h)
    signal = pulses(d, h, t)
    rows = []
    p = model(d, t, x, f, signal, y)
    evaluate(d, t, u, signal, y, p, rows)
    reaction(d, t, signal, y, rows, x, f)
    for mode in ["all", "reverse", "random", "every"]:
        partner(d, t, u, signal, y, rows, x, f, mode)
    pd.DataFrame(rows).to_csv(OUT / "jarrahview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
