"""Quince. Anonymous cues on a quiet preplant side.

Primary fixed before fitting. Fit rows, scope cue, give: Response vs State.
At a regular 5v5 pause require no friendly gun discharge in ages 0..63.
Cue means a gun discharge within estimated 2000 units of at least one
friendly player at ages 32..63. Use 8 Hz interpolated poses to estimate a
potential pulse. Only the anonymous pulse reaches the model. Close uses
1100 units. Step messages use reported radii with 2 Hz interpolated poses,
excluding any 125ms bin with a friendly pulse in range. Fine uses 8 Hz.
No claim that a cue was perceived, communicated or caused an action.
Allies share state and screen reports. Potential sight uses Zephyr-family
estimates of map, field of view, scope, smoke and flash. No unseen rival
locations, emitter metadata or opposing gear enter player forecasts.

Give means this team deals opposing firearm HP before the other side
during ticks 64..320. Take reverses direction. Early counts gun damage
either way, friendly firearm discharge or any death during ticks 1..63,
all disqualifying Give and Take. Fire requires a friendly firearm discharge
by +320 without Early. Same-side ties count for direction, cross-side
ties fail. Lead and Fall require positive and negative surviving-player
margin at both +320 and +448 ticks, respectively. Hold adds Lead to Give.
Loss adds Fall to Take. Won is eventual victory. Ended rounds retain final
counts. No outcome selects forecasts.

Base contains friendly HP, gear, weapon status, clock, movement, sampled
sight and older firing. Pooled adds gun and step totals. State adds which
types of listeners (HP, gear and sight) may hear shots. Response adds
movement, turn and convergence toward allies' prior gaze markers during
last 32 ticks of possible listeners. Lag shifts motion 64 ticks earlier,
Peer shifts listeners cyclically among teammates, During uses the recent
half-second cue. Steps and Other repeat for step cues and shifted labels.

Context adds own step emission, friendly audibility and equipment controls
to Base. Fire adds firearm reports. Both adds step reports to Fire. Prior
substitutes steps a second earlier, Combined includes friendly steps.
Special models refit per side. Transfer all uses CT only, Terror T only.
Omit exclusions remove one map from scoring. Ready means side full HP
with no potential contact at three latest half-second samples. Messages
omits two demos without steps from scoring. Positive score gain favors
named model over reference in Brier, signed uses squared margin error.
All fits omit test teams, event and map, development only. Intervals are
pointwise bootstraps of series holding forecasts fixed. Beyond primary
all results exploratory.

Call and Report take first threshold per side-round. Gain there is
observed minus predicted. Lead median seconds on success. Teams in Report
means CT with a step report. Actor counts successes attributed to a unique
pair whose dealer potentially received a step. Pick trains all five players
at every eligible pause. For each outcome choose the largest individual
probability. Give, Take and Hold require one distinct first HP pair.
Fire requires a unique earliest teammate. Credit score ties fractionally,
count all forecasts including no event. Base uses actor movement, weapon,
friendly activity and team step totals. Own adds personal step counts by
half-second, Old shifts back a second, Peer rotates among teammates.
Count selects highest unmodeled occupancy. Alerts scores only at the first
CT step-report call at Both >=.20. Transfer first uses earliest CT clock.

Response rows compare one listener with one nonlistener per mixed clock.
Minimize prior relative speed difference /125, cumulative turn difference
/120 and gear difference /5000. Match requires sum <.3 and same current
armed flag. Turn exceeds 20 degrees cumulative yaw over the latest half
second. Turn_change subtracts the half-second prior to the cue window.
Pretrend compares that earlier period against the preceding half-second.
Steady adds neither above threshold in both prior intervals. Stable also
requires neither received a step in the earlier second. Latest uses a
concurrent pulse and is descriptive. These comparisons condition on
silence through the pause. Matching itself may induce regression to mean.

All, first and split are retrospective paired audits only. Both sides
quiet, one has an anonymous step and one lacks one. Symmetric uses T as
reference when reports agree. Exchange additionally requires no opposing
shot through +63. Conversion adds persistent checkpoint margin. Opening
uses checkpoint margin alone. First takes earliest within subgroup. Split
selects earliest asymmetric clock before subgrouping, then compares sides
by economy and role. Gear means reporting side minus opposite sum. Equal
requires absolute gap <3000. Gun requires both totals at least 18000.
Actor requires a reporting player in a unique first pair. Residual uses
observed win difference minus difference of separate side forecasts.
Selection and confounding prevent causal inference.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from groveview16 import clock
from history16 import OUT, development
from laurelview16 import sight
from northview16 import first_call, norm
from rotateroute16 import bootstrap


def rows(d, h):
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    pre = (h[:, -1, :, 5] > 0).all(1) & ~h[:, -1, :, 13].any(1)
    quiet = ~counts[:, -2:].reshape(len(d), 2, 2, 5).any((1, 3))
    r, side = np.where(pre[:, None] & quiet)
    team = side[:, None] * 5 + np.arange(5)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 2 + side
    ticks = clock(d)
    start = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        start[ix] = ix.min()
    raw = np.load(OUT / "popfire-local.npz")["events"]
    own_fire = np.full((len(r), 5), 999)
    first = np.full((len(r), 2), 999)
    death = first.copy()
    dealer = np.full(len(r), -1)
    victim = np.full(len(r), -1)
    margin = np.zeros((len(r), 2))
    possible = []
    for k, z in enumerate(r):
        a, b = np.searchsorted(raw[:, 0], [start[z], start[z] + 1])
        ev = raw[a:b]
        dt = ev[:, 1] - ticks[z]
        i, j, gun, kind, amount = ev[:, 2:].T
        shot = (gun == 1) & (kind == 2) & (i >= 0)
        prior = shot & (dt <= 0) & (dt > -64)
        assert not (i[prior] // 5 == side[k]).any()
        if prior.any():
            possible.append(np.c_[np.full(prior.sum(), k), -dt[prior], i[prior]])
        friendly = i // 5 == side[k]
        contact = (kind == 0) & (gun == 1) & (amount > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        future = (dt > 0) & (dt <= 320)
        act = shot & friendly & future
        np.minimum.at(own_fire[k], i[act] % 5, dt[act])
        for code, select in enumerate([friendly, ~friendly]):
            first[k, code] = dt[future & contact & select].min(initial=999)
            fell = (j // 5 == side[k]) if code else (j // 5 != side[k])
            death[k, code] = dt[future & (kind == 1) & fell].min(initial=999)
        earliest = first[k].min()
        pair = np.unique(ev[contact & future & (dt == earliest), 2:4], axis=0)
        if len(pair) == 1:
            dealer[k], victim[k] = pair[0]
        for index, horizon in enumerate([320, 448]):
            lost = j[(kind == 1) & (dt > 0) & (dt <= horizon)]
            assert (lost >= 0).all() and len(lost) == len(np.unique(lost))
            margin[k, index] = np.where(lost // 5 == side[k], -1, 1).sum()
    k, age, i = np.vstack(possible).T
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    frame = 16 - age // 8
    weight = (age % 8)[:, None, None] / 8
    pos = (1 - weight) * pose[r[k], frame, :, :3] + weight * pose[r[k], frame - 1, :, :3]
    distance = norm(pos[np.arange(len(k))[:, None], team[k]] - pos[np.arange(len(k)), i, None])

    def pulses(radius):
        event, player = np.where(distance <= radius)
        bits = np.zeros((len(r), 5, 8), bool)
        bits[k[event], player, age[event] // 8] = True
        return bits

    bits = pulses(2000)
    lag = first.min(1)
    shot = own_fire.min(1)
    # Include all earlier gun HP, own discharges and deaths as failures.
    clean = (lag >= 64) & (shot >= 64) & (death.min(1) >= 64)
    give = clean & (first[:, 0] < first[:, 1])
    take = clean & (first[:, 1] < first[:, 0])
    won = d.win.to_numpy(int)[r] == (side == 0)
    lead = (margin > 0).all(1)
    fall = (margin < 0).all(1)
    y = dict(
        give=give,
        take=take,
        fire=clean & (shot <= 320),
        hold=give & lead,
        loss=take & fall,
        won=won,
        lead=lead,
        fall=fall,
        early=~clean,
        convert=give & won,
    )
    t = dict(
        r=r,
        team=team,
        side=side,
        j=side * 5,
        seq=seq,
        lag=lag,
        shot=shot,
        clean=clean,
        dealer=dealer,
        victim=victim,
        own_fire=own_fire,
        death=death,
        margin=margin,
        bits=bits,
        close=pulses(1100),
        quiet_history=counts[r[:, None], :2, team].sum(2),
    )
    return t, y


def heading(x):
    return np.stack([np.cos(np.deg2rad(x)), np.sin(np.deg2rad(x))], axis=-1)


def build(d, h, t):
    r, team = t["r"], t["team"]
    n = len(r)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r[:, None], :, team]
    assert (pose[:, :, :, 5] > 0).all()
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], -1, team]
    visible, flash, steps = sight(h, t)
    state = h[r[:, None], -1, team]
    armed = (ready[:, :, 0] >= 4) & (ready[:, :, 1] > 0) & (ready[:, :, 2] == 0) & ~flash
    sec = d.seconds.to_numpy()[r] / 100
    hp = state[:, :, 5]
    gear = state[:, :, 7]
    recent = pose[:, :, 12, 5] - hp
    old = pose[:, :, 8, 5] - pose[:, :, 12, 5]
    view = visible.any(-1)
    hazard = view[:, :, -1]
    rank = (visible[:, :, -1].sum(1)).max(1)
    basic = np.c_[
        np.ones(n) * 4,
        t["side"],
        sec,
        sec**2,
        sec < 0.2,
        sec > 0.6,
        gear.mean(1) / 5000,
        gear.min(1) / 5000,
        (gear < 2000).sum(1),
        hp.sum(1) / 500,
        hp.min(1) / 100,
        (hp < 100).sum(1),
        recent.sum(1) / 100,
        old.sum(1) / 100,
        (recent > 0).sum(1),
        (old > 0).sum(1),
        t["quiet_history"].sum(1) / 10,
        armed.sum(1),
        flash.sum(1),
        (ready[:, :, 0] == 4).sum(1),
        view.sum(1),
        hazard.any(1),
        rank,
        visible[:, :, -1].any(1).sum(1),
        visible[:, :, -1].sum(2).max(1),
    ]

    def moves(end):
        hist = pose[:, :, end - 4 : end + 1]
        start = hist[:, :, 0]
        here = hist[:, :, -1]
        delta = here[:, :, :2] - start[:, :, :2]
        speed = norm(delta)
        pace = norm(np.diff(hist[:, :, :, :2], axis=2))
        turns = np.abs(wrap(np.diff(hist[:, :, :, 3], axis=2)))
        aim = heading(here[:, :, 3])
        marker = start[:, :, :2] + 800 * heading(start[:, :, 3])
        toward = marker[:, None] - here[:, :, None, :2]
        previous = marker[:, None] - start[:, :, None, :2]
        weight = np.exp(-norm(start[:, None, :, :3] - start[:, :, None, :3]) / 600) * (~np.eye(5, dtype=bool))
        after = (toward * aim[:, :, None]).sum(-1) / norm(toward).clip(1)
        before = (previous * heading(start[:, :, 3])[:, :, None]).sum(-1) / norm(previous).clip(1)
        change = (after - before) * weight
        progress = (norm(previous) - norm(toward)) * weight
        return np.stack(
            [
                speed / 125,
                speed > 70,
                speed < 10,
                pace[:, :, -1] / 32,
                (pace[:, :, 0] > 18) & (pace[:, :, -1] < 8),
                turns.sum(2) / 60,
                turns.sum(2) > 20,
                (aim * delta).sum(2) / 125,
                weight.sum(2) / 3,
                change.max(2),
                change.min(2),
                progress.max(2) / 100,
                progress.min(2) / 100,
                change.max(1),
                progress.max(1) / 100,
            ],
            axis=-1,
        )

    last = moves(16)
    prior = moves(8)
    t["earliest"] = moves(4)
    gun = t["bits"][:, :, 4:].any(2)
    immediate = t["bits"][:, :, :4].any(2)
    pulse = steps[:, :, 1] > 0

    def summaries(b):
        cnt = b.sum(2)
        return np.c_[cnt.sum(1) / 5, cnt.max(1), (cnt > 0).sum(1), cnt.sum(1) > 0, (cnt > 0).all(1), (cnt > 1).sum(1)]

    events = np.c_[
        summaries(t["bits"][:, :, 4:]),
        summaries(t["bits"][:, :, :4]),
        steps[:, :, :2].sum(1) / 5,
        (steps[:, :, :2] > 0).sum(1),
        pulse.any(1),
    ]

    def hearing(who):
        return np.c_[
            (who * armed).sum(1),
            (who * hazard).sum(1),
            (who * recent).sum(1) / 100,
            (who * hp).sum(1) / 500,
            (who * gear).sum(1) / 20000,
            (who * steps[:, :, 1]).sum(1) / 5,
        ]

    def reactions(motion, who):
        return (motion * who[:, :, None]).sum(1) / 3

    current = np.roll(gun, 1, axis=1)
    blocks = dict(
        basic=basic,
        events=events,
        motion=np.c_[last.mean(1), last.max(1), prior.mean(1)],
        listener=hearing(gun),
        response=reactions(last, gun),
        lag=reactions(prior, gun),
        peer=reactions(last, current),
        during=reactions(last, immediate),
        steps=reactions(last, pulse),
        other=reactions(last, np.roll(pulse, 1, axis=1)),
        close=reactions(last, t["close"][:, :, 4:].any(2)),
    )
    t.update(
        gun=gun,
        latest=immediate,
        pulse=pulse,
        fresh=~view.any((1, 2)) & (hp == 100).all(1),
        motion=last,
        previous=prior,
        armed=armed,
        visible=hazard,
        injured=(old + recent) > 0,
        state=state,
        step=steps,
        gear=gear,
        view=view,
    )
    cols = {}
    start = 0
    for key, v in blocks.items():
        cols[key] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    base = np.r_[cols["basic"], cols["motion"]]
    pooled = np.r_[base, cols["events"]]
    direct = np.r_[pooled, cols["listener"]]
    sets = dict(base=base, pooled=pooled, state=direct)
    for key in ["response", "lag", "peer", "during", "steps", "other", "close"]:
        sets[key] = np.r_[direct, cols[key]]
    return np.column_stack(list(blocks.values())).astype(float) / 2, sets


def evaluate(d, t, y, p, out):
    r = t["r"]
    gun = t["gun"].any(1)
    step = t["pulse"].any(1)
    for tag, scope in dict(
        cue=gun,
        all=r >= 0,
        fresh=gun & t["fresh"],
        mixed=gun & ~t["gun"].all(1),
        step=step,
        isolated=gun & ~t["latest"].any(1),
        recent=t["latest"].any(1),
    ).items():
        if scope.sum() < 20:
            continue
        ci = bootstrap(d, r[scope])
        for k, (task, actual) in enumerate(y.items()):
            if tag not in ["cue", "all"] and task not in ["give", "take", "won", "hold"]:
                continue
            a = actual[scope]
            scores = {name: (v[scope, k] - a) ** 2 for name, v in p.items()}
            for name, ref in [
                ("response", "state"),
                ("response", "peer"),
                ("response", "lag"),
                ("response", "during"),
                ("response", "close"),
                ("state", "base"),
                ("pooled", "base"),
                ("state", "pooled"),
                ("steps", "state"),
                ("steps", "other"),
            ]:
                if task != "give" and (name != "response" or ref != "state"):
                    continue
                if tag not in ["cue", "all"] and ref not in ["state", "base"]:
                    continue
                err = scores[name]
                base = scores[ref]
                out.append(
                    dict(
                        test="fit",
                        scope=tag,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(a),
                        events=a.sum(),
                        rate=a.mean(),
                        estimate=p[name][scope, k].mean(),
                        brier=err.mean(),
                        base=base.mean(),
                        **ci(base - err),
                    )
                )


def additional(d, h, t, matrix, sets):
    from tideview16 import pool, render

    r, team = t["r"], t["team"]
    seq = np.unique(r)
    path = OUT / "quinceview-audio-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["r"], seq)
            normal, high = f["normal"], f["high"]
    else:
        files = [OUT / "tideview_local" / f"{a}_{b}.npz" for a, b in d.groupby(["series", "demo"]).indices]
        raw = np.vstack([np.load(f)["rows"] for f in files])
        keep = raw[np.isin(raw[:, 0], seq)]

        def listen(fine):
            all_steps, ally, _ = render(h, seq, keep, np.zeros(len(keep), bool), fine)
            return np.stack([pool(all_steps) & ~pool(ally), pool(ally), pool(all_steps)]).reshape(3, len(seq), 10, 4, 4)

        normal = listen(False)
        high = listen(True)
        np.savez_compressed(path, r=seq, normal=normal, high=high)
    g = np.searchsorted(seq, r)
    personal, friend, allsteps = normal[:, g[:, None], team]
    precise = high[0, g[:, None], team]
    np.testing.assert_array_equal(personal.sum(3), t["step"])
    shot = t["bits"].reshape(len(r), 5, 2, 4)
    made = np.load(OUT / "demosound-local.npz")["events"][r[:, None], -4:, team, 1, 0][:, :, ::-1]

    def volume(x):
        count = x.sum(-1)
        return np.column_stack(
            [
                np.c_[v.sum(1) / 5, v.max(1), (v > 0).sum(1), v.sum(1) > 0, (v > 0).all(1), (v > 1).sum(1)]
                for v in count.transpose(2, 0, 1)
            ]
        )

    def bins(a):
        return volume(a[:, :, :2])

    def role(s):
        received = s[:, :, :2].any((2, 3))
        return np.c_[
            (received * t["armed"]).sum(1),
            (received * t["visible"]).sum(1),
            (received * t["injured"]).sum(1),
            (s[:, :, 0].sum(2) * t["motion"][:, :, 0]).sum(1) / 5,
            (s[:, :, 1].sum(2) * t["motion"][:, :, 0]).sum(1) / 5,
            (s[:, :, 1].sum(2) * t["motion"][:, :, 6]).sum(1) / 5,
        ]

    equipment = t["gear"]
    budget = np.c_[
        (equipment.sum(1) / 25000) ** 2,
        (equipment > 4000).sum(1),
        (equipment < 1000).sum(1),
        (t["gear"].sum(1) / 25000) * t["side"],
    ]
    flags = (made[:, :, :2] > 0).sum(1)
    t["emitted"] = flags.sum(1) > 0
    t["heard"] = personal[:, :, :2].any((1, 2, 3))
    t["squad"] = personal[:, :, :2].any((2, 3))
    t["full"] = personal[:, :, :2].sum((1, 2, 3))
    t["per"] = personal
    t["alone"] = t["squad"].sum(1) == 1
    t["sound"] = shot.any((1, 2, 3))
    t["occupancy"] = personal[:, :, :2].any(1).sum((1, 2))
    t["many"] = t["occupancy"] >= 3
    t["step_owner"] = made[:, :, :2].sum(2) > 0
    t["listener"] = personal[:, :, 0].any(2)
    step = personal[:, :, :2].reshape(len(r), 5, 8)
    shared = (step.sum(1) >= 2).sum(1)
    old = personal[:, :, 2:]
    mix = np.c_[
        flags,
        made[:, :, :2].sum(1) / 5,
        made[:, :, :2].max(1),
        budget,
        t["emitted"],
        t["step_owner"].sum(1),
        bins(friend),
    ]
    contact = np.c_[
        shared,
        t["occupancy"],
        t["full"] / 5,
        (step.sum(2) > 1).sum(1),
        t["emitted"] * t["heard"],
        np.min(np.where(step.any(1), np.arange(8)[None, :], 8), axis=1) / 8,
    ]
    block = dict(
        mix=mix,
        fire=volume(shot),
        near=volume(t["close"].reshape(len(r), 5, 2, 4)),
        pulse=bins(personal),
        prior=volume(old),
        fine=bins(precise),
        combined=bins(allsteps),
        assignment=role(personal),
        wrong=role(np.roll(personal, 1, axis=1)),
        shared=contact,
    )
    cols = {}
    start = matrix.shape[1]
    for key, v in block.items():
        cols[key] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    context = np.r_[sets["base"], cols["mix"]]
    shotset = np.r_[context, cols["fire"]]
    pulse = np.r_[context, cols["pulse"]]
    both = np.r_[shotset, cols["pulse"]]
    sets.update(context=context, fire=shotset, near=np.r_[context, cols["near"]], pulse=pulse, both=both)
    for name in ["prior", "fine", "combined"]:
        sets[name] = np.r_[shotset, cols[name]]
    for name in ["assignment", "wrong", "shared"]:
        sets[name] = np.r_[both, cols[name]]
    return np.c_[matrix, np.column_stack(list(block.values())) / 2]


def controls(d, t, y, p, out):
    r = t["r"]
    history = t["heard"]
    groups = dict(
        all=r >= 0,
        step=history,
        gun=t["sound"],
        heard_only=history & ~t["emitted"],
        clean=t["fresh"],
        hidden=~t["view"].any((1, 2)),
        reported=history & ~t["sound"],
    )
    for tag, scope in groups.items():
        ci = bootstrap(d, r[scope])
        for col, (task, val) in enumerate(y.items()):
            if task not in ["give", "take", "won", "early", "hold", "fall", "lead"]:
                continue
            a = val[scope]
            score = {k: (pred[scope, col] - a) ** 2 for k, pred in p.items()}
            for name, ref in [
                ("both", "fire"),
                ("both", "pulse"),
                ("fire", "context"),
                ("both", "prior"),
                ("fine", "both"),
                ("both", "combined"),
                ("assignment", "both"),
                ("assignment", "wrong"),
                ("shared", "both"),
            ]:
                if tag != "all" and (task not in ["give", "take", "won"] or ref != "fire"):
                    continue
                b = score[name]
                c = score[ref]
                out.append(
                    dict(
                        test="control",
                        scope=tag,
                        task=task,
                        name=name,
                        ref=ref,
                        n=scope.sum(),
                        events=a.sum(),
                        rate=a.mean(),
                        estimate=p[name][scope, col].mean(),
                        brier=b.mean(),
                        base=c.mean(),
                        **ci(c - b),
                    )
                )


def symmetry(d, t, y, p, out):
    # Use the other side only for post-hoc comparisons, never as inputs.
    r = t["r"]
    grid = np.full((len(d), 2), -1)
    grid[r, t["side"]] = np.arange(len(r))
    partner = grid[r, 1 - t["side"]]
    mixed = (partner >= 0) & t["heard"] & ~t["heard"][partner]
    symmetric = (partner >= 0) & (t["heard"] == t["heard"][partner])
    early = (t["shot"] < 64) | (t["shot"][partner] < 64)
    t["both_quiet"] = partner >= 0
    t["asymmetric"] = mixed
    for scope, flag in dict(
        asymmetric=mixed,
        fresh=mixed & t["fresh"] & t["fresh"][partner],
        soundless=mixed & ~t["emitted"],
        both_emit=mixed & t["emitted"] & t["emitted"][partner],
        repeated=mixed & t["many"],
        one=mixed & t["alone"],
        t_only=mixed & (t["side"] == 0),
        ct_only=mixed & (t["side"] == 1),
        symmetric=symmetric & (t["side"] == 0),
    ).items():
        if flag.sum() < 20:
            continue
        cand = np.flatnonzero(flag)
        ix = cand[np.unique(t["seq"][cand] // 2, return_index=True)[1]]
        for sub, k in [("all", cand), ("first", ix)]:
            ci = bootstrap(d, r[k])
            opp = partner[k]
            strict = ~early[k]
            for task, pos, neg in [
                ("exchange", y["give"][k] & strict, y["take"][k] & strict),
                ("opening", y["lead"][k], y["fall"][k]),
                ("conversion", y["hold"][k] & strict, y["loss"][k] & strict),
                ("won", y["won"][k], y["won"][opp]),
            ]:
                delta = pos.astype(float) - neg
                out.append(
                    dict(
                        test=sub,
                        scope=scope,
                        task=task,
                        n=len(k),
                        events=pos.sum(),
                        rate=pos.mean(),
                        opposite=neg.mean(),
                        wins=y["won"][k].mean(),
                        **ci(delta),
                    )
                )
                if task == "won" and scope in ["asymmetric", "fresh", "soundless", "both_emit", "repeated"]:
                    for name in ["fire", "both", "base", "pooled"]:
                        prob = p[name][:, list(y).index("won")]
                        gap = prob[k] - prob[opp]
                        out.append(
                            dict(
                                test=sub + "_residual",
                                scope=scope,
                                task=task,
                                name=name,
                                n=len(k),
                                events=pos.sum(),
                                rate=pos.mean(),
                                estimate=gap.mean(),
                                **ci(delta - gap),
                            )
                        )
    for scope, ids in dict(
        all=r >= 0,
        cue=t["gun"].any(1),
        mixed=mixed,
        fresh=t["fresh"],
        heard=t["heard"],
        unheard=~t["heard"],
        sole=t["heard"] & ~t["emitted"],
        quiet=partner >= 0,
        both=t["emitted"] & t["heard"],
        many=t["many"],
    ).items():
        if ids.sum() < 10:
            continue
        for task, negative in [("give", "take"), ("hold", "loss"), ("lead", "fall")]:
            a = y[task][ids]
            b = y[negative][ids]
            k = list(y).index(task)
            q = list(y).index(negative)
            truth = a.astype(float) - b
            ci = bootstrap(d, r[ids])
            for name, ref in [("both", "fire"), ("both", "prior"), ("pulse", "context")]:
                estimate = p[name][ids, k] - p[name][ids, q]
                other = p[ref][ids, k] - p[ref][ids, q]
                error = (estimate - truth) ** 2
                base = (other - truth) ** 2
                out.append(
                    dict(
                        test="signed",
                        scope=scope,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(truth),
                        events=a.sum(),
                        rate=a.mean(),
                        opposite=b.mean(),
                        estimate=estimate.mean(),
                        brier=error.mean(),
                        base=base.mean(),
                        **ci(base - error),
                    )
                )


def calls(d, t, y, p, out):
    r = t["r"]
    seq = t["seq"]
    for tag, scope in dict(
        all=r >= 0,
        gun=t["gun"].any(1),
        step=t["heard"],
        sole=t["heard"] & ~t["emitted"],
        repeated=t["many"],
        fresh=t["fresh"] & t["heard"],
    ).items():
        for name in ["both", "fire", "pulse"]:
            if name != "both" and tag not in ["all", "step"]:
                continue
            for task, cuts in dict(give=[0.10, 0.15, 0.20, 0.25], fire=[0.20, 0.30, 0.40], hold=[0.05, 0.10]).items():
                if task == "hold" and name != "both":
                    continue
                estimate = p[name][:, list(y).index(task)]
                for cut in cuts:
                    ix = first_call(t, seq, scope & (estimate >= cut), estimate)
                    if len(ix) < 20:
                        continue
                    actual = y[task][ix]
                    success = ix[actual]
                    lag = t["shot" if task == "fire" else "lag"][success]
                    out.append(
                        dict(
                            test="call",
                            scope=tag,
                            task=task,
                            name=name,
                            n=len(ix),
                            cut=cut,
                            events=actual.sum(),
                            rate=actual.mean(),
                            estimate=estimate[ix].mean(),
                            possible=np.unique(seq[scope & y[task]]).size,
                            rounds=np.unique(seq[scope]).size,
                            false=(~actual).sum(),
                            early=y["early"][ix].sum(),
                            opposite=y["take"][ix].mean(),
                            hold=y["hold"][ix].sum(),
                            wins=y["won"][ix].mean(),
                            lead=np.median(lag) / 64 if len(lag) else np.nan,
                            seconds2=(lag >= 128).sum(),
                            **bootstrap(d, r[ix])(actual - estimate[ix]),
                        )
                    )
                    if tag == "step" and task == "give" and name == "both" and cut == 0.2:
                        for mask in [y["hold"][ix] & y["won"][ix], y["loss"][ix], ~actual & ~y["early"][ix]]:
                            if mask.any():
                                i = ix[mask][0]
                                print(
                                    "example",
                                    r[i],
                                    t["side"][i],
                                    t["squad"][i],
                                    t["emitted"][i],
                                    estimate[i],
                                    t["lag"][i],
                                    t["shot"][i],
                                    t["margin"][i],
                                    y["won"][i],
                                )


def decompose(d, t, y, p, out):
    r = t["r"]
    pairs = np.full((len(d), 2), -1)
    pairs[r, t["side"]] = np.arange(len(r))
    peer = pairs[r, 1 - t["side"]]
    idx = np.flatnonzero(t["asymmetric"])
    first = idx[np.unique(t["seq"][idx] // 2, return_index=True)[1]]
    strict = t["shot"][peer] >= 64
    own = t["gear"].sum(1)
    signed = own - own[peer]
    both = t["fresh"] & t["fresh"][peer]
    s = t["side"]
    many = t["many"]
    # Actor and economy audit uses paired pauses for interpretation only.
    for name, subset in dict(
        all=r >= 0,
        equal=np.abs(signed) < 3000,
        low=signed <= -3000,
        high=signed >= 3000,
        gun=(own >= 18000) & (own[peer] >= 18000),
        early=d.seconds.to_numpy()[r] < 25,
        late=d.seconds.to_numpy()[r] >= 25,
        clean=both,
        many=many,
        silent=~t["emitted"],
    ).items():
        for sidename, which in [("t", s == 0), ("ct", s == 1)]:
            k = first[subset[first] & which[first]]
            if len(k) < 15:
                continue
            ci = bootstrap(d, r[k])
            give = y["give"][k] & strict[k]
            take = y["take"][k] & strict[k]
            role = t["squad"][k]
            receiver = (t["team"][k] == t["dealer"][k, None]) & role
            victim = (t["team"][k] == t["victim"][k, None]) & role
            dealer = receiver.any(1) & give
            hurt = victim.any(1) & take
            for key, a, b in [
                ("first", give, take),
                ("actor", dealer, hurt),
                ("won", y["won"][k], y["won"][peer[k]]),
                ("convert", give & y["lead"][k], take & y["fall"][k]),
            ]:
                out.append(
                    dict(
                        test="split",
                        scope=name,
                        name=sidename,
                        task=key,
                        n=len(k),
                        events=a.sum(),
                        rate=a.mean(),
                        opposite=b.mean(),
                        gear=signed[k].mean(),
                        clock=d.seconds.to_numpy()[r[k]].mean(),
                        wins=y["won"][k].mean(),
                        **ci(a.astype(float) - b),
                    )
                )
    for selected, scope in [
        ("step", t["heard"]),
        ("cue", t["gun"].any(1)),
        ("everyone", r >= 0),
        ("first", np.isin(np.arange(len(r)), first)),
    ]:
        for side in (0, 1):
            ids = np.flatnonzero(scope & (s == side))
            ci = bootstrap(d, r[ids])
            for k, (task, truth) in enumerate(y.items()):
                if task not in ["give", "take", "hold", "won", "early"]:
                    continue
                risk = {name: (a[ids, k] - truth[ids]) ** 2 for name, a in p.items()}
                for model, ref in [
                    ("both", "fire"),
                    ("both", "prior"),
                    ("special", "both"),
                    ("special", "special_base"),
                ]:
                    a = risk[model]
                    b = risk[ref]
                    out.append(
                        dict(
                            test="ct" if side else "t",
                            scope=selected,
                            name=model,
                            ref=ref,
                            task=task,
                            n=len(ids),
                            events=truth[ids].sum(),
                            rate=truth[ids].mean(),
                            estimate=p[model][ids, k].mean(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def responders(d, t, y, out):
    r = t["r"]
    first_fire = t["own_fire"] == t["shot"][:, None]
    first_fire &= t["shot"][:, None] <= 320
    first_fire &= first_fire.sum(1)[:, None] == 1
    dealer = (t["team"] == t["dealer"][:, None]) & y["give"][:, None]
    victim = (t["team"] == t["victim"][:, None]) & y["take"][:, None]
    for name, listener in dict(shot=t["gun"], step=t["pulse"], latest=t["listener"]).items():
        mixed = listener.any(1) & ~listener.all(1)

        # Match responder to silent teammate by movement before the reference
        # half-second, condition on initial availability for narrower audit.
        def delta(a):
            return np.abs(a[:, :, None] - a[:, None, :])

        dist = delta(t["previous"][:, :, 0]) + 0.5 * delta(t["previous"][:, :, 5]) + delta(t["gear"]) / 5000
        m = np.where(listener[:, :, None] & ~listener[:, None, :], dist, np.inf).reshape(len(r), 25)
        a, b = np.divmod(m.argmin(1), 5)
        v = np.arange(len(r))
        same = (t["armed"][v, a] == t["armed"][v, b]) & (m.min(1) < 0.3)
        opened = t["motion"][:, :, 6]
        slow = t["motion"][:, :, 4]
        prev = t["previous"]
        clear = ~t["per"][:, :, 2:].any((2, 3))
        new = clear[v, a] & clear[v, b]
        same_emit = t["step_owner"][v, a] == t["step_owner"][v, b]
        steady = (
            (prev[v, a, 6] == 0) & (prev[v, b, 6] == 0) & (t["earliest"][v, a, 6] == 0) & (t["earliest"][v, b, 6] == 0)
        )
        for tag, sel in dict(
            steady=steady & same & mixed,
            stable=steady & same & mixed & new,
            mixed=mixed,
            fresh=mixed & t["fresh"] & same,
            match=mixed & same,
            onset=mixed & same & new,
            owners=mixed & same & same_emit,
            ct=mixed & same & (t["side"] == 1),
            t=mixed & same & (t["side"] == 0),
        ).items():
            if name != "step" and tag not in ["match", "mixed", "fresh"]:
                continue
            ix = np.flatnonzero(sel)
            if len(ix) < 20:
                continue
            ci = bootstrap(d, r[ix])
            for task, vals in dict(
                turn=opened,
                brake=slow,
                prior=prev[:, :, 6],
                pretrend=prev[:, :, 6] - t["earliest"][:, :, 6],
                turn_change=opened - prev[:, :, 6],
                pace_change=t["motion"][:, :, 0] - prev[:, :, 0],
                treated=first_fire,
                late=first_fire & t["clean"][:, None],
                give=dealer,
                take=victim,
                hold=dealer & y["hold"][:, None],
            ).items():
                rate = vals[ix, a[ix]]
                alt = vals[ix, b[ix]]
                out.append(
                    dict(
                        test="response",
                        scope=tag,
                        name=name,
                        task=task,
                        n=len(ix),
                        rate=rate.mean(),
                        opposite=alt.mean(),
                        **ci(rate.astype(float) - alt),
                    )
                )


def transfer(d, t, y, p, out):
    r = t["r"]
    team = t["side"] == 1
    first = first_call(t, t["seq"], team, np.zeros(len(r)))
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    log = np.load(OUT / "popfire-local.npz")["events"]
    ok = np.isin(demo[r], demo[log[log[:, 5] == 3, 0]])
    area = d["map"].to_numpy()[r]
    history = t["per"][:, :, 2:].any((1, 2, 3))
    for scope, valid in dict(
        all=team,
        terror=~team,
        report=team & t["heard"],
        silent=team & ~t["sound"],
        no_prior=team & ~history,
        ready=team & t["fresh"],
        first=np.isin(np.arange(len(r)), first),
        no_made=team & ~t["emitted"],
        messages=team & ok,
        early=team & (d.seconds.to_numpy()[r] < 25),
    ).items():
        ci = bootstrap(d, r[valid])
        for i, (task, value) in enumerate(y.items()):
            if task not in ["give", "take", "won", "hold", "early"]:
                continue
            truth = value[valid]
            err = {name: (a[valid, i] - truth) ** 2 for name, a in p.items()}
            for name, ref in [
                ("both", "fire"),
                ("both", "prior"),
                ("both", "combined"),
                ("both", "base"),
                ("special", "special_base"),
                ("special", "special_old"),
            ]:
                if scope not in ["all", "terror"] and task not in ["give", "won"]:
                    continue
                if scope not in ["all", "terror"] and (name != "both" or ref not in ["fire", "prior"]):
                    continue
                e = err[name]
                delta = err[ref] - e
                drop = np.array([delta[area[valid] != tag].mean() for tag in np.unique(area[valid])])
                out.append(
                    dict(
                        test="transfer",
                        scope=scope,
                        task=task,
                        name=name,
                        ref=ref,
                        n=len(truth),
                        events=truth.sum(),
                        rate=truth.mean(),
                        estimate=p[name][valid, i].mean(),
                        base=err[ref].mean(),
                        brier=e.mean(),
                        omit_min=drop.min(),
                        omit_max=drop.max(),
                        **ci(delta),
                    )
                )
    for label, require in dict(teams=team, t=~team, blind=team & t["fresh"], repeated=team & t["many"]).items():
        for name in ["special", "both", "fire"]:
            forecast = p[name][:, 0]
            mask = require & t["heard"]
            for cut in [0, 0.15, 0.20, 0.25, 0.3]:
                ix = first_call(t, t["seq"], mask & (forecast >= cut), forecast)
                if len(ix) < 12:
                    continue
                hit = y["give"][ix]
                k = ix[hit]
                match = (t["team"][k] == t["dealer"][k, None]) & t["squad"][k]
                out.append(
                    dict(
                        test="report",
                        scope=label,
                        task="give",
                        name=name,
                        n=len(ix),
                        rate=hit.mean(),
                        events=hit.sum(),
                        estimate=forecast[ix].mean(),
                        cut=cut,
                        possible=np.unique(t["seq"][mask & y["give"]]).size,
                        rounds=np.unique(t["seq"][mask]).size,
                        false=(~hit).sum(),
                        opposite=y["take"][ix].mean(),
                        hold=y["hold"][ix].sum(),
                        wins=y["won"][ix].mean(),
                        actor=match.any(1).sum(),
                        early=y["early"][ix].sum(),
                        seconds2=(t["lag"][k] >= 128).sum(),
                        lead=np.median(t["lag"][k]) / 64 if len(k) else np.nan,
                        **bootstrap(d, r[ix])(hit - forecast[ix]),
                    )
                )


def identify(d, t, y, p, out):
    # Conditional on the replay alert only at evaluation. Fit every
    # member of every quiet side before any future contact is known.
    r = t["r"]
    team = t["team"]
    hits = (t["dealer"][:, None] == team) & y["give"][:, None]
    hurt = (t["victim"][:, None] == team) & y["take"][:, None]
    first = (t["own_fire"] == t["shot"][:, None]) & y["fire"][:, None]
    first &= first.sum(1)[:, None] == 1
    hold = hits & y["hold"][:, None]
    n = len(r)
    target = np.stack([hits, hurt, first, hold], axis=2).reshape(-1, 4)
    state = t["state"]
    pulse = t["per"]
    cue = pulse[:, :, :2].sum(3)
    total = cue.sum(1)
    base = np.stack(
        [
            state[:, :, 5] / 100,
            state[:, :, 7] / 5000,
            state[:, :, 11],
            t["armed"],
            t["visible"],
            t["injured"],
            t["step_owner"],
            t["gun"],
            t["latest"],
            t["quiet_history"] / 10,
        ],
        2,
    )
    group = np.c_[np.ones(n) * 4, t["side"], total / 5, t["heard"], t["many"], d.seconds.to_numpy()[r] / 100]

    def own(v):
        count = v.sum(3)
        return np.concatenate([count, (count > 0), (count >= 2)], axis=2)

    blocks = dict(
        base=np.concatenate([np.repeat(group[:, None], 5, axis=1), base, t["motion"]], axis=2),
        own=own(pulse[:, :, :2]),
        old=own(pulse[:, :, 2:]),
        peer=own(np.roll(pulse[:, :, :2], 1, axis=1)),
        response=t["motion"] * t["pulse"][:, :, None],
        before=t["previous"] * t["pulse"][:, :, None],
    )
    cols = {}
    start = 0
    for key, v in blocks.items():
        cols[key] = np.arange(start, start + v.shape[2])
        start += v.shape[2]
    names = {"base": cols["base"]}
    for key in ["own", "old", "peer"]:
        names[key] = np.r_[names["base"], cols[key]]
    for key in ["response", "before"]:
        names[key] = np.r_[names["own"], cols[key]]
    matrix = np.concatenate(list(blocks.values()), axis=2).reshape(n * 5, -1).astype(float) / 2
    ranked = fit(d, np.repeat(r, 5), matrix, target, names)
    alert = first_call(t, t["seq"], (t["side"] == 1) & t["heard"] & (p["both"][:, 0] >= 0.20), p["both"][:, 0])
    for scope, ids in dict(
        all=np.arange(n),
        alerts=alert,
        ct=np.flatnonzero((t["side"] == 1) & t["heard"]),
        t=np.flatnonzero((t["side"] == 0) & t["heard"]),
    ).items():
        ci = bootstrap(d, r[ids])
        for col, (task, label) in enumerate(
            zip(["give", "take", "fire", "hold"], [hits, hurt, first, hold], strict=True)
        ):

            def pick(v, label=label, ids=ids):
                # Fractional credit for tied top ranks.
                top = v == v.max(1, keepdims=True)
                return (label[ids] * top).sum(1) / top.sum(1)

            capture = {name: pick(v[:, col].reshape(n, 5)[ids]) for name, v in ranked.items()}
            capture["chance"] = pick(np.zeros((len(ids), 5)))
            capture["count"] = pick(cue[ids].sum(2))
            for name, ref in [
                ("own", "base"),
                ("own", "old"),
                ("own", "peer"),
                ("own", "count"),
                ("count", "chance"),
                ("response", "own"),
                ("response", "before"),
            ]:
                if task != "give" and ref not in ["base", "old", "own"]:
                    continue
                a = capture[name]
                b = capture[ref]
                out.append(
                    dict(
                        test="pick",
                        scope=scope,
                        name=name,
                        ref=ref,
                        task=task,
                        n=len(a),
                        events=a.sum(),
                        rate=a.mean(),
                        opposite=b.mean(),
                        possible=label[ids].sum(),
                        **ci(a - b),
                    )
                )


def run():
    d, h = development()[:2]
    t, y = rows(d, h)
    x, sets = build(d, h, t)
    x = additional(d, h, t, x, sets)
    target = np.column_stack(list(y.values()))
    pred = fit(d, t["r"], x, target, sets)
    for side in (0, 1):
        mask = t["side"] == side
        spec = {"special": sets["both"], "special_base": sets["fire"], "special_old": sets["prior"]}
        small = fit(d, t["r"][mask], x[mask], target[mask], spec)
        for name, v in small.items():
            pred.setdefault(name, np.zeros_like(pred["both"]))[mask] = v
    out = []
    evaluate(d, t, y, pred, out)
    controls(d, t, y, pred, out)
    symmetry(d, t, y, pred, out)
    calls(d, t, y, pred, out)
    decompose(d, t, y, pred, out)
    responders(d, t, y, out)
    transfer(d, t, y, pred, out)
    identify(d, t, y, pred, out)
    pd.DataFrame(out).to_csv(OUT / "quinceview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
