"""Sapphire. Audible proxies, friendly movement and first contact after a kill.

Development only. Include an opposing gun kill producing a one-player
difference in either direction. Single death at the kill tick. Both teams
remain active, round continuing, unchanged roster at one or two seconds.
Construct two independent friendly perspectives at each pause. Quiet means
no friendly gun discharge or anonymous gun pulse on any friendly channel
in the preceding half-second. Silence anywhere in the demo is a separate
spectator-only sensitivity and never gates the friendly view.

Primary at one second in quiet teams. Predict the friendly participant
in the next unique opposing gun HP pair within 5 seconds with no new
recorded gun discharge or gun HP anywhere before one second. Score summed
Brier, including none. Early encounters and no action remain negatives.
Compare adding personal step cues to motion, screen, team reports and
earlier cues. No condition on future survival, duration or activity.

Reports use player_sound steps (1100 units) and weapon_fire gun
discharges (2000 units) with eight-tick bins. Exclude self, suppress
a channel in any bin where an in-range teammate emits it. Interpolate
stored 8-tick positions through the decision and use quadrant relative
to current heading. Screens use static map rays, field of view, scope,
smoke and flash estimates. Roster, friendly telemetry and aggregate
screen contacts assumed shareable. No hidden opponent identities or
positions enter forecasts. These are simulated reports. They cannot
establish hearing, communication, attention, causation or intent.

The direct model applies ridge on each quiet team's living rows, then
clips and caps summed predicted event mass at one. None takes remaining
mass. Pools both landmarks in training. Frozen uses the kill and prior
quarter second plus known decision age. State updates status, spacing
and actions. Motion adds movement and turns over one second. Update
adds estimated current screens. Team adds pooled latest reports, Sound
also personal step features. Count uses bin flags only. Role cycles
current steps among teammates while keeping the killer fixed. Swapped
cycles everyone on the team, singleton falls back to self. Misplaced
cycles motion terms within role. Stale shifts personal reports earlier
by half a second. Newest and Earlier use one quarter second each.
Blind drops updated screens, Personal drops fresh pooled reports.

Contact names the friendly dealer or recipient of first opposing gun
HP (unique pair) at any lead, Late requires at least a second to HP,
Clean additionally no gun discharge anywhere in that first second.
Direction splits Clean by dealer or recipient. Shot names the first
unique discharger when friendly, Late_shot also requires a second of
lead. Death names a unique friendly next death. Breaks names a friendly
killer or victim if that death is from an opposing gun, Clear_break also
requires one second before death and any shot. All horizons end at
5 seconds or earlier round end. Win uses eventual friendly victory.
Labels derived from demo events, 64 ticks per second. Anonymous slots
printed one-based. Missing event marker 999.

Stages is exploratory after the primary score. Multiply the probability
of one second without new gunfire or opposing gun HP, the probability
of first contact by five seconds given that pause and the share of
that contact assigned to each teammate. Early ends without shots are
quiet and no contact. Only training rows are filtered for conditional
fits. Pooled friendly means and maxima feed two clipped ridge fits
(penalty 40). A ridge fit (35) on centered friendly features estimates
conditional actor probability minus uniform. Floor at .005 before
normalizing. Same uses the current steps. Plain omits new steps in
assignment only. Wrong reassigns them within role and Old uses earlier
steps. No_steps omits latest steps for both rates and actor shares.
Raw fits the overall rate directly with the same actor shares. Direct
and Team instead use the original model. First_only omits step updates
from the conditional event rate. Composition compares teams with and
without any recent unmatched step report. These are associations.

Strict holds out event, teams and map, Teams permits maps and Maps
holds out only maps. Intervals resample series holding predictions fixed.
Brier gains are reduction vs reference. First (direct) and Timely
(stages) take earliest threshold per round and side, highest risk player.
Gain there compares observed against expected. Lead and Shot_lead are
medians in seconds among correct names with the corresponding event.
Early counts calls with gunfire or opposing gun HP before one second.
One and Two denote decision ages in seconds. Choice1 and Large1 need at
least two or three surviving teammates including self. Global1 requires
no shot anywhere in the past half-second. Silent1 and Silent2 require
none since the initial kill. These latter global filters are retrospective
only. First1 takes the first quiet one-second decision per round and side.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, load, norm, times
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from rubyview16 import candidate, loss, outcomes
from salalbank16 import geometry


def cohort(d):
    old, raw = load()
    chunks = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as u:
            np.testing.assert_array_equal(f["ix"], u["ix"])
            chunks.append((f["ix"], f["x"][:, 3:], u["remaining"]))
    order = np.concatenate([u[0] for u in chunks]).argsort()[old["idx"]]
    grid = np.concatenate([u[1] for u in chunks])[order]
    remaining = np.concatenate([u[2] for u in chunks])[order]
    np.testing.assert_array_equal(grid[:, 0], old["x"][:, 1])
    live = old["live"]
    leading = live[:, :5].sum(1) - live[:, 5:].sum(1)
    deaths = raw[raw[:, 5] == 1]
    lo, hi = np.searchsorted(deaths[:, 0], [old["r"], old["r"] + 1])
    lasts = np.array(
        [
            deaths[l:h, 1][deaths[l:h, 1] > q].min(initial=q + 129) - q if (deaths[l:h, 1] == q).sum() == 1 else 0
            for l, h, q in zip(lo, hi, old["tick"], strict=True)
        ]
    )
    groups = []
    for offset in (64, 128):
        ready = (
            (np.abs(leading) == 1)
            & (remaining > offset)
            & (lasts > offset)
            & (live == (grid[:, offset // 8, :, 5] > 0)).all(1)
        )
        groups.append(np.flatnonzero(ready))
    ix = np.concatenate(groups)
    age = np.repeat([64, 128], list(map(len, groups)))
    bank = grid[ix[:, None], age[:, None] // 8 + np.arange(-8, 1)]
    before = {k: v[ix] for k, v in old.items()}
    t = {k: before[k] for k in ["i", "j", "r", "live"]}
    t.update(age=age, tick=before["tick"] + age, seconds=before["seconds"] + age / 64, diff=leading[ix])
    print("active", len(ix), list(map(len, groups)), flush=True)
    geo = geometry(d, bank[:, [-1]], t["r"], t["seconds"][:, None])
    t.update(x=bank[:, [6, 8]], geom=np.concatenate([before["geom"][:, 1:], geo], axis=1))
    times(before, raw, d)
    return t, before, raw, bank


def signals(t, raw, bank):
    r = t["r"]
    n = len(r)
    left, right = np.searchsorted(raw[:, 0], [r, r + 1])
    notes = np.zeros((n, 10, 2, 8, 4), bool)
    own = np.zeros((n, 10, 2, 8), float)
    gun_since = np.zeros(n, bool)
    global_recent = np.zeros(n, bool)
    shot = np.full(n, 999)
    next_i = np.full(n, -1)
    early = np.zeros(n, bool)
    for h, (l, b) in enumerate(zip(left, right, strict=True)):
        _, tick, src, dst, gun, kind, dmg = raw[l:b].T
        lag = tick - t["tick"][h]
        weapon = (gun == 1) & (kind == 2)
        gun_since[h] = np.any(weapon & (lag > -t["age"][h]) & (lag <= 0))
        global_recent[h] = np.any(weapon & (lag > -32) & (lag <= 0))
        shot[h] = lag[(lag > 0) & (lag <= 320) & weapon].min(initial=999)
        early[h] = (shot[h] < 64) or np.any(
            (lag > 0)
            & (lag < 64)
            & (kind == 0)
            & (gun == 1)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
            & (dmg > 0)
        )
        if shot[h] < 999:
            actors = np.unique(src[(lag == shot[h]) & weapon])
            if len(actors) == 1:
                next_i[h] = actors[0]
        valid = (lag > -64) & (lag <= 0) & (src >= 0) & ((kind == 3) | weapon)
        age = -lag[valid]
        j = src[valid]
        channel = weapon[valid].astype(int)
        bins = age // 8
        np.add.at(own[h], (j, channel, bins), 1)
        poses = bank[h, :, :, :3]
        frac = (age % 8)[:, None, None] / 8
        x = poses[8 - bins] * (1 - frac) + poses[7 - bins] * frac
        vec = x[np.arange(len(x)), j, None] - x
        ears = np.arange(10)
        near = (np.linalg.norm(vec, axis=-1) <= np.where(channel, 2000, 1100)[:, None]) & (j[:, None] != ears)
        friend = j[:, None] // 5 == ears // 5
        group = (bins[:, None] + 8 * channel[:, None]) * 10 + ears
        other = np.bincount(group[near & friend], minlength=160) == 0
        u, v = np.where(near & other[group])
        bearing = np.rad2deg(np.arctan2(vec[u, v, 1], vec[u, v, 0])) - bank[h, -1, v, 3]
        sector = (((bearing + 45) % 360) // 90).astype(int)
        notes[h, v, channel[u], bins[u], sector] = True
    t.update(
        own=own[:, :, :, :2],
        notes=notes,
        history=own,
        silent=~gun_since,
        world=~global_recent,
        next_shot=shot,
        emitter=next_i,
        early_action=early,
    )


def features(t, before, bank, a, i):
    past, moved, view0, prior = candidate(before, a, i)
    state, motion, view, context = candidate(t, a, i)
    party = 2 * a + i // 5
    size = np.bincount(party)
    start = size.cumsum() - size
    seq = np.arange(len(party))
    peer = start[party] + (seq - start[party] + 1) % size[party]
    hero = i == t["i"][a]
    role = np.where(hero, seq, np.where(hero[peer], peer[peer], peer))
    assert np.all((party == party[role]) & (hero == hero[role]))
    own = t["history"][a, i]
    notes = t["notes"][a, i]
    heard = notes.any(-1)
    loud = own[:, 1, :4].any(1) | heard[:, 1, :4].any(1)
    quiet = ~np.logical_or.reduceat(loud, start)
    np.testing.assert_array_equal(quiet | ~np.repeat(t["world"], 2), True)
    p = t["diff"][a]
    advantage = (p > 0) == (i < 5)
    friend = bank[a, :, i]
    xyz = friend[:, :, :3]
    intervals = xyz[:, [2, 4, 6, 8]] - xyz[:, [0, 2, 4, 6]]
    norms = norm(intervals)
    route = norms.sum(1)
    delta = xyz[:, -1] - xyz[:, 0]
    age = t["age"][a]
    shifted = friend[:, -1, 3, None] - friend[:, [0, 2, 4, 6], 3]
    change = np.deg2rad(shifted)
    turn = np.cos(change)
    current = np.deg2rad(friend[:, -1, 3])
    orient = np.c_[np.cos(current), np.sin(current)]
    now = xyz[:, -1]
    party_x = np.add.reduceat(now, start, axis=0) / size[:, None]
    center = party_x[party]
    old = xyz[:, 0]
    previous = (np.add.reduceat(old, start, axis=0) / size[:, None])[party]
    rel = norm(old - previous) - norm(now - center)
    path = np.c_[
        norms / 60,
        route / 250,
        norm(delta) / 250,
        (delta[:, :2] * orient).sum(1) / 250,
        (norms[:, 0] - norms[:, -1]) / 60,
        turn,
        rel / 250,
        norm(now - center) / 1000,
    ]

    def team(z):
        return (np.add.reduceat(z.astype(float), start, axis=0) / size[:, None])[party]

    def cue(bits):
        count = bits.any(2)
        side = bits[:, :, 1:].any(2)
        lateral = bits[:, :, 1].any(1).astype(float) - bits[:, :, 3].any(1)
        return np.c_[
            count,
            side,
            side.any(1),
            count.sum(1) / 4,
            bits[:, :, 0].any(1),
            count.any(1)[:, None] * context,
            lateral * np.sin(change[:, 2]),
        ]

    def own_info(bits):
        return np.c_[bits.any(-1).sum(2) / 4, bits[:, :, :, 1:].any((2, 3))]

    pulse = notes[:, 0, :4]
    previous_steps = notes[:, 0, 4:]
    old_flags = own_info(notes[:, :, 4:])
    raw = own.reshape(len(a), -1)
    recent = own_info(notes[:, :, :4])
    stamp = own_info(before["sounds"][a, i])
    blocks = dict(
        frozen=np.c_[past, moved, view0, advantage, age == 128, stamp, team(stamp)],
        gear=np.c_[state[:, 6:], raw, team(raw), old_flags, team(old_flags)],
        movement=np.c_[motion, path],
        view=view,
        group=team(recent),
        step=cue(pulse),
        swapped=cue(pulse[peer]),
        role=cue(pulse[role]),
        stale=cue(previous_steps),
        count=pulse.any(2),
        reverse=cue(np.roll(pulse, 2, axis=-1)),
        wrongmove=np.c_[motion[role], path[role]],
        newest=cue(pulse[:, :2]),
        earlier=cue(pulse[:, 2:]),
    )
    scale = np.c_[
        state[:, [4, 8, 9, 10, 12, 13, 14, 16, 17]],
        state[:, -5:],
        previous_steps.any((1, 2)),
        heard[:, 1, 4:].any(1),
        own[:, 1, 4:].any(1),
        prior[:, 0],
        motion,
        path,
        view,
    ]
    pulse_only = np.c_[pulse.any((1, 2)), pulse.any(2).sum(1) / 4, pulse[:, :, 1:].any((1, 2))]
    pool = np.c_[
        state[start][:, [0, 1, 2, 5, 6, 7]],
        age[start] / 128,
        advantage[start],
        team(scale)[start],
        np.maximum.reduceat(scale, start, axis=0),
    ]
    sound_pool = np.c_[pool, team(pulse_only)[start], np.maximum.reduceat(pulse_only, start, axis=0)]
    centered = scale - team(scale)
    steps = pulse_only - team(pulse_only)
    history_steps = previous_steps.any(2).astype(float)
    history_steps -= team(history_steps)
    t.update(
        pooled=pool,
        pulse_pool=sound_pool,
        actors=dict(
            plain=centered,
            same=np.c_[centered, steps],
            wrong=np.c_[centered, steps[role]],
            old=np.c_[centered, history_steps],
        ),
    )
    offset = 0
    cols = {}
    for k, x in blocks.items():
        cols[k] = np.arange(offset, offset + x.shape[1])
        offset += x.shape[1]
    m = np.column_stack(list(blocks.values())).astype(float)
    base = "frozen gear"
    update = base + " movement view"
    team_model = update + " group"
    models = dict(
        frozen="frozen",
        state=base,
        motion=base + " movement",
        update=update,
        team=team_model,
        sound=team_model + " step",
        no_motion=base + " view group step",
        misplaced=base + " wrongmove view group step",
        blind=base + " movement group step",
        personal=update + " step",
    )
    for name in ["swapped", "role", "stale", "count", "reverse", "newest", "earlier"]:
        models[name] = team_model + " " + name
    t.update(
        party=party,
        sizes=size,
        quiet=quiet,
        seen=context[:, 0],
        advantage=advantage[start],
        pulse=pulse.any((1, 2)),
        oldpulse=previous_steps.any((1, 2)),
        hero=hero,
    )
    return m, {k: np.concatenate([cols[v] for v in z.split()]) for k, z in models.items()}


def prepare():
    d = development()[0]
    t, old, raw, bank = cohort(d)
    signals(t, raw, bank)
    outcomes(t, raw, d)
    np.testing.assert_array_equal(t["any_shot"], t["next_shot"])
    a, i = np.where(t["live"])
    m, forms = features(t, old, bank, a, i)
    involved = (t["actor"][a] == i) | (t["victim"][a] == i)
    named = (t["dead"][a] == i) | (t["drops"][a] == i)
    clean = t["clean"][a]
    first = t["next_shot"][a]
    later = first >= 64
    clear = (t["death"][a] >= 64) & later
    shoot = t["emitter"][a] == i
    dead = t["dead"][a] == i
    y = dict(
        clean=clean & involved,
        contact=involved,
        late=t["late"][a] & involved,
        shot=shoot,
        late_shot=shoot & later,
        take=(t["victim"][a] == i) & clean,
        give=(t["actor"][a] == i) & clean,
        death=dead,
        breaks=named,
        clear_break=clear & named,
        win=t["t_win"][a] == (i < 5),
    )
    print("quiet perspectives", t["quiet"].sum(), "rows", len(a), "steps", t["pulse"].sum())
    return d, t, a, i, m, forms, y


def law(p, group, i, size):
    pred = {}

    def pack(keys):
        q = np.zeros((len(size), 5 * len(keys)))
        for h, k in enumerate(keys):
            q[group, 5 * h + i % 5] = p[k]
        return q / np.maximum(1, q.sum(1))[:, None]

    for label in ("contact", "late", "clean", "shot", "late_shot", "death", "breaks", "clear_break"):
        pred[label] = pack([label])
    pred["direction"] = pack(["give", "take"])
    pred["any"] = pred["clean"].sum(1, keepdims=True)
    pred["win"] = (np.bincount(group, p["win"]) / size)[:, None]
    return pred


def scored(d, t, k, actual, p, split, rows):
    a = k // 2
    r = t["r"][a]
    one = t["age"][a] == 64
    scopes = dict(one=one, two=~one)
    if split == "strict":
        scopes.update(
            silent1=one & t["silent"][a],
            silent2=~one & t["silent"][a],
            ahead=one & t["advantage"][k],
            behind=one & ~t["advantage"][k],
            opponents_quiet=one & t["world"][a],
            opening=one & (np.maximum(t["live"][a, :5].sum(1), t["live"][a, 5:].sum(1)) == 5),
        )
    for scope, use in scopes.items():
        stats = bootstrap(d, r[use])
        for label, target in actual.items():
            main = scope in ("one", "two")
            if not main and label not in ("clean", "contact", "late_shot"):
                continue
            if split != "strict" and label not in ("clean", "contact", "late", "late_shot", "clear_break"):
                continue
            tests = [
                ("sound", "team"),
                ("sound", "role"),
                ("sound", "stale"),
                ("sound", "no_motion"),
                ("update", "frozen"),
            ]
            if main and split == "strict":
                tests.extend(
                    [
                        ("motion", "state"),
                        ("update", "motion"),
                        ("team", "update"),
                        ("sound", "misplaced"),
                        ("sound", "count"),
                        ("sound", "swapped"),
                        ("sound", "reverse"),
                        ("sound", "newest"),
                        ("sound", "earlier"),
                        ("sound", "blind"),
                        ("sound", "personal"),
                    ]
                )
            z = target[use]
            for model, ref in tests:
                q = p[model][label][use]
                b = p[ref][label][use]
                v = loss(q, z)
                baseline = loss(b, z)
                rows.append(
                    dict(
                        test="brier",
                        scope=scope,
                        split=split,
                        label=label,
                        model=model,
                        ref=ref,
                        n=len(z),
                        hits=z.sum(),
                        rate=z.sum(1).mean(),
                        pred=q.sum(1).mean(),
                        brier=v.mean(),
                        baseline=baseline.mean(),
                        **stats(baseline - v),
                    )
                )


def first_calls(d, t, k, actual, p, rows):
    a = k // 2
    r = t["r"][a]
    team = k % 2
    tick = t["tick"][a]
    row = np.arange(len(k))
    one = t["age"][a] == 64
    for scope, mask in dict(one=one, two=~one, earliest=r >= 0, silent=one & t["silent"][a]).items():
        for label, cut, wait in [
            ("clean", 0.10, "case"),
            ("clean", 0.20, "case"),
            ("contact", 0.3, "case"),
            ("late", 0.2, "case"),
            ("late_shot", 0.2, "next_shot"),
            ("clear_break", 0.10, "death"),
        ]:
            if scope not in ("one", "two") and label != "clean":
                continue
            for model in ("sound", "team"):
                z = p[model][label]
                name = z.argmax(1)
                prob = z[row, name]
                ids = first(2 * r + team, tick, prob, mask & (prob >= cut))
                if len(ids) == 0:
                    continue
                truth = actual[label][row, name] > 0
                h = ids[truth[ids]]
                lag = t[wait][a[h]]
                later = (t["next_shot"][a[h]] >= 64) & (lag >= 64)
                picks = name + 5 * team
                wrong = actual[label][ids].any(1) & ~truth[ids]
                rows.append(
                    dict(
                        test="first",
                        scope=scope,
                        split="strict",
                        label=label,
                        model=model,
                        n=len(ids),
                        hits=len(h),
                        false=len(ids) - len(h),
                        other=wrong.sum(),
                        rate=truth[ids].mean(),
                        pred=prob[ids].mean(),
                        rounds=len(np.unique((2 * r + team)[mask])),
                        cut=cut,
                        lead=np.median(lag) / 64 if len(h) else None,
                        lead1=(lag >= 64).sum(),
                        clean=later.sum(),
                        killer=(picks[h] == t["i"][a[h]]).sum(),
                        won=(t["t_win"][a[h]] == (team[h] == 0)).sum(),
                        **bootstrap(d, r[ids])(truth[ids] - prob[ids]),
                    )
                )
                if model == "sound" and scope == "one" and label == "clean" and cut == 0.10:
                    compare = p["team"][label][row, name]
                    step = t["notes"][a, picks, 0, :4].any((1, 2))
                    change = (prob > compare) & step
                    for j in np.r_[h[change[h]][:3], ids[change[ids] & ~truth[ids]][:2]]:
                        b = a[j]
                        print(
                            "example",
                            r[j],
                            d.iloc[r[j]]["map"],
                            int(d.iloc[r[j]]["round"]),
                            "tick",
                            tick[j],
                            "killer",
                            t["i"][b] + 1,
                            "name",
                            picks[j] + 1,
                            "prior,new",
                            round(compare[j], 3),
                            round(prob[j], 3),
                            "pair",
                            t["actor"][b] + 1,
                            t["victim"][b] + 1,
                            "lag",
                            t["case"][b],
                            "shot",
                            t["next_shot"][b],
                            "twin",
                            t["t_win"][b],
                        )


def stages(d, t, k, ids, i, z, truth, p, split, rows):
    r = t["r"][k // 2]
    clean = truth["any"][:, 0]
    wait = ~t["early_action"][k // 2]
    assert not np.any(clean[~wait])
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    if split == "maps":
        arena = d["map"].to_numpy()[r[ix]]
        folds = [(arena != q, arena == q) for q in np.unique(arena)]
    else:
        folds = list(partners(d, r[ix], 0, "both", split == "strict"))
    np.testing.assert_array_equal(sum(te.astype(int) for tr, te in folds), np.ones(len(ix)))
    size = t["sizes"][k]
    used = t["quiet"][t["party"]]
    x = {name: m[used] for name, m in t["actors"].items()}
    rate = {name: np.zeros((len(r), 3)) for name in ("pooled", "pulse_pool")}
    weights = {name: np.zeros(len(i)) for name in x}
    adjusted = z["clean"].astype(float) - 1 / size[ids]
    for train, test in folds:
        tr = train[g]
        te = test[g]
        for name in rate:
            m = t[name][k]
            reg = np.eye(m.shape[1]) * 40
            reg[0, 0] = 0
            for col, (mask, label) in enumerate([(tr, wait), (tr & wait, clean), (tr, clean)]):
                a = m[mask]
                w = np.linalg.solve(a.T @ a + reg, a.T @ label[mask])
                rate[name][te, col] = (m[te] @ w).clip(0, 1)
        labels = (tr & (clean > 0))[ids]
        for name, design in x.items():
            a = design[labels]
            w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 35, a.T @ adjusted[labels])
            weights[name][te[ids]] = design[te[ids]] @ w
    base = rate["pooled"]
    cue = rate["pulse_pool"]
    shares = {}
    for name, v in weights.items():
        q = (v + 1 / size[ids]).clip(0.005, 1)
        out = np.zeros_like(truth["clean"])
        out[ids, i % 5] = q / np.bincount(ids, q)[ids]
        np.testing.assert_allclose(out.sum(1), 1)
        shares[name] = out
    total = cue[:, 0] * cue[:, 1]
    estimates = {name: total[:, None] * v for name, v in shares.items()}
    estimates.update(
        direct=p["sound"]["clean"],
        team=p["team"]["clean"],
        raw=cue[:, 2, None] * shares["same"],
        no_steps=(base[:, 0] * base[:, 1])[:, None] * shares["plain"],
        first_only=(cue[:, 0] * base[:, 1])[:, None] * shares["same"],
    )
    groups = dict(one=t["age"][k // 2] == 64, two=t["age"][k // 2] == 128)
    if split == "strict":
        one = groups["one"]
        no_view = ~np.logical_or.reduceat(t["seen"][used], np.r_[0, size.cumsum()[:-1]])
        groups.update(
            silent1=one & t["silent"][k // 2],
            global1=one & t["world"][k // 2],
            large1=one & (size >= 3),
            solo1=one & (size == 1),
            choice1=one & (size >= 2),
            unsighted1=one & no_view,
            ahead1=one & t["advantage"][k],
            behind1=one & ~t["advantage"][k],
        )
        first_team = first(2 * r + k % 2, t["tick"][k // 2], np.zeros(len(k)), one)
        groups["first1"] = np.isin(np.arange(len(k)), first_team)
    emitted = np.bincount(ids, t["pulse"][used]) > 0
    for name, mask in groups.items():
        for scope, coverage in [("signal", emitted), ("none", ~emitted)]:
            ix = mask & coverage
            if split == "strict" and name in ("one", "two", "choice1", "silent1"):
                rows.append(
                    dict(
                        test="composition",
                        scope=name,
                        split=split,
                        label=scope,
                        n=ix.sum(),
                        hits=clean[ix].sum(),
                        rate=clean[ix].mean(),
                        early=(~wait[ix]).sum(),
                        pred=total[ix].mean(),
                        silence=cue[ix, 0].mean(),
                        conditional=cue[ix, 1].mean(),
                    )
                )
    for key, mask in groups.items():
        stats = bootstrap(d, r[mask])
        for name, prob in estimates.items():
            if name == "same":
                continue
            if key not in ("one", "two") and name not in ("direct", "plain", "wrong", "no_steps", "raw"):
                continue
            target = truth["clean"][mask]
            q = estimates["same"][mask]
            lhs = loss(q, target)
            rhs = loss(prob[mask], target)
            rows.append(
                dict(
                    test="stages",
                    scope=key,
                    split=split,
                    label="clean",
                    model="same",
                    ref=name,
                    n=len(q),
                    hits=target.sum(),
                    rate=target.sum(1).mean(),
                    pred=q.sum(1).mean(),
                    brier=lhs.mean(),
                    baseline=rhs.mean(),
                    **stats(rhs - lhs),
                )
            )
        for j, goal in [(0, wait), (2, clean)]:
            lhs = (cue[mask, j] - goal[mask]) ** 2
            rhs = (base[mask, j] - goal[mask]) ** 2
            rows.append(
                dict(
                    test="stage_rate",
                    scope=key,
                    split=split,
                    label="silence" if j == 0 else "clean",
                    model="pulses",
                    ref="plain",
                    n=mask.sum(),
                    hits=goal[mask].sum(),
                    pred=cue[mask, j].mean(),
                    rate=goal[mask].mean(),
                    brier=lhs.mean(),
                    baseline=rhs.mean(),
                    **stats(rhs - lhs),
                )
            )
    if split == "strict":
        for model in ("same", "plain", "no_steps"):
            q = estimates[model]
            name = q.argmax(1)
            probability = q.max(1)
            correct = truth["clean"][np.arange(len(r)), name] > 0
            for key, mask in groups.items():
                if key not in ("one", "two", "silent1", "choice1", "large1", "global1"):
                    continue
                for cut in (0.10, 0.20, 0.30):
                    ix = first(2 * r + k % 2, t["tick"][k // 2], probability, mask & (probability >= cut))
                    if not len(ix):
                        continue
                    h = ix[correct[ix]]
                    lag = t["case"][k[h] // 2]
                    actor = 5 * (k % 2) + name
                    designated = t["i"][k // 2] == actor
                    fired = t["next_shot"][k[h] // 2]
                    received = t["victim"][k[h] // 2] == actor[h]
                    if model == "same" and key == "choice1" and cut == 0.10:
                        pulse = t["notes"][k // 2, actor, 0, :4].any((1, 2))
                        simple = estimates["no_steps"][np.arange(len(k)), name]
                        chosen = pulse & (probability > simple) & ~designated
                        for j in np.r_[h[chosen[h]][:3], ix[chosen[ix] & ~correct[ix]][:2]]:
                            b = k[j] // 2
                            print(
                                "stages",
                                int(r[j]),
                                d.iloc[r[j]]["map"],
                                int(d.iloc[r[j]]["round"]),
                                "tick",
                                t["tick"][b],
                                "killer",
                                t["i"][b] + 1,
                                "name",
                                actor[j] + 1,
                                "size",
                                size[j],
                                "no steps,new",
                                round(simple[j], 3),
                                round(probability[j], 3),
                                "pair",
                                t["actor"][b] + 1,
                                t["victim"][b] + 1,
                                "lag",
                                t["case"][b],
                                "shot",
                                t["next_shot"][b],
                                "global quiet",
                                t["silent"][b],
                                "twin",
                                t["t_win"][b],
                            )
                    rows.append(
                        dict(
                            test="timely",
                            scope=key,
                            split=split,
                            label="clean",
                            model=model,
                            cut=cut,
                            n=len(ix),
                            hits=len(h),
                            rate=correct[ix].mean(),
                            pred=probability[ix].mean(),
                            false=len(ix) - len(h),
                            eligible=len(np.unique((2 * r + k % 2)[mask])),
                            solo=(size[ix] == 1).sum(),
                            previous=designated[h].sum(),
                            receiver=received.sum(),
                            shot_lead=np.median(fired[fired < 999]) / 64 if (fired < 999).any() else None,
                            early=(~wait[ix]).sum(),
                            lead=np.median(lag) / 64 if len(h) else None,
                            **bootstrap(d, r[ix])(correct[ix] - probability[ix]),
                        )
                    )


def main():
    d, t, a, i, m, forms, y = prepare()
    rows = []
    used = t["quiet"][t["party"]]
    group = t["party"][used]
    k, ids = np.unique(group, return_inverse=True)
    slots = i[used]
    size = t["sizes"][k]
    z = {name: w[used] for name, w in y.items()}
    truth = law(z, ids, slots, size)
    for split, p in forecast(d, dict(r=t["r"][a[used]]), m[used], forms, z):
        estimates = {name: law(values, ids, slots, size) for name, values in p.items()}
        scored(d, t, k, truth, estimates, split, rows)
        stages(d, t, k, ids, slots, z, truth, estimates, split, rows)
        if split == "strict":
            first_calls(d, t, k, truth, estimates, rows)
    pd.DataFrame(rows).to_csv(OUT / "sapphireview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
