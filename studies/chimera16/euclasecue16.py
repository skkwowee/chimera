"""Euclase. Quiet approach, step bearing and turn before the first shot.

Development-only preplant Monazite clocks. Two players alive on each
side at minimum. No gunshot or opposing positive damage by anyone
over ticks -63..0. All living players are potential helpers. Also
report the exact two Monazite nominees. Never filter on subsequent
action or survival. The same encounter can involve several players.

Primary set before fitting. On all eligible players, strict five-way
summed Brier for which sector contains the opponent of their first
unique firearm damage exchange by +192. Require one second of lead
before any global gunshot or opposing HP. Early action, missing or
tied hits count as none. Sectors refer to the opponent at the read,
relative to the listener's yaw at -32. No future position. Shift vs
Add tests the interaction between a step quadrant at -31..-16 and
a subsequent reorientation by the read. Both have personal and allied
state, movements and turns, step quadrants and final orientation.
No opposing locations or identity in these predictors. Sector and
source labels use spectator truth. Neither audio nor intent is known.

Monaziteview-style step bearings use interpolated 8 Hz poses, time
bins of eight ticks and a 1100-unit radius. Drop bins where another
nearby teammate also emitted a step. Ignore the listener's own steps.
The previous 64 ticks form four 16-tick groups, facing frozen at -32.
All angles are horizontal. Sectors are front, positive 90 degrees,
back and negative 90 degrees. Motion uses friendly-only telemetry.
Count adds sector counts, active bin counts and the new facing sector.
Bearing adds sector flags. Wrong substitutes the nearest ally's flags,
in their own frame. Unmasked ignores contamination. Add also has main
effects for prior and intermediate turn sector and a front match.
Shift adds the nonfront match to the -31..-16 report. Before, Mid,
Opposite change the listener turn, Ear switches the report to the
ally's ear, Stale and Recent shift the extra report back and forward
16 ticks. Signed uses lateral agreement with sine of turn. After
uses only rotation from -16. Paired sums Signed and After.

Ridge 70, clip to [0,1], shrink if sum exceeds one. Strict excludes
event, both teams and map. Teams allows maps. Maps holds out maps
only. Paired series bootstrap intervals at fixed predictions. First
is earliest aligned turn per round. Hidden excludes current open
static rays from or to any enemy. Nominee is Monazite's nearest ally
of a potential contest, selected from spectator geometry. Helper rows
refit on these alone for Monazite's five-state matchup target, ridge
40. Spectator replicates Competition. Plus adds Shift. Rich_bearing
and Rich_count use Bearing and Count. Folds overlap throughout.
Global_sector and its directional derivatives require one second
before global action. Half requires 0.5 s. Personal applies the full
lead only to the eventual pair. Raw_sector has no lead constraint.
Current reindexes sectors by updated yaw. Same and Emit additionally
require the opponent as a masked step emitter in the same sector
during -31..-16. Danger requires subsequent or immediate death,
Convert survival and killing the same opponent. Loss and Dead score
any death with and without the lead constraint. All deaths count
through +320 or round end. Win has no lead requirement.

Stable restricts to exactly one lateral side in the report interval
and turns <12 degrees in each of two 16-tick windows through -16.
Toward or Away means the final heading falls into the reported or
opposite lateral sector. Small turns 12..<45 degrees that way. Held
stays <12. Source is raw matching contact with the emitter. Matched
compares these groups to Held using exact strata of movement, side,
repeated reports, prior reports and competing directions, weighted
by overlap. Gain is rate difference. Cells with no hits can have
overly narrow descriptive bootstrap intervals.

Alert rows select one player and sector on the first qualifying
clock per round. Budget100 thresholds are retrospective. Gain against
Count changes only sector on those same players. Common freezes
the first clock qualifying under either model, then each chooses
its own player and sector. Fix_listener holds the first rule's
player fixed. Lead and damage are median seconds among correct calls.
Positive gains in forecast comparisons reduce Brier. Examples use
one-based team slots, 64 ticks/s, 999 missing and 193 for no hit.
Secondary analyses are exploratory with no multiplicity correction.
"""

import numpy as np
import pandas as pd
from allaniteview16 import sector
from bastnasiteview16 import wrap
from garnetcue16 import stats
from history16 import OUT
from monazitecue16 import design as competition
from monazitecue16 import labels as link_targets
from monazitecue16 import load
from onyxcue16 import alerts
from peonycue16 import slot
from varisciteview16 import ridge


def samples():
    u, f = load()
    one = np.arange(0, len(u["r"]), 2)
    live = u["live"][one]
    frame = u["frame"].iloc[one].reset_index(drop=True)
    r = u["r"][one]
    tick = u["tick"][one]
    snap = u["snap"][one]
    a, m = np.where(live)
    q = np.arange(len(m))
    w = one[a]
    side = m[:, None] // 5 == np.arange(10) // 5
    ally = side & live[a] & (m[:, None] != np.arange(10))
    distance = np.linalg.norm(snap[a, :, :3] - snap[a, m, None, :3], axis=2)
    k = np.where(ally, distance, 1e6).argmin(1)
    assert ally[q, k].all()
    nom = u["m"][w + m // 5] == m
    assert nom.sum() == 2 * len(one)
    enemy = np.arange(5) + 5 * (1 - m[:, None] // 5)
    states = f["state"].reshape(len(one), 10, 5, -1)
    hidden = ~states[a, m, :, 13:15].any((1, 2))
    group = u["group"][w]
    damage = u["damage"]
    forward = damage[w[:, None], m[:, None] * 5 + enemy % 5]
    backward = damage[w[:, None], enemy * 5 + m[:, None] % 5]
    time = np.c_[forward, backward]
    low = time.min(1)
    hit = time.argmin(1)
    raw = (low <= 192) & ((time == low[:, None]).sum(1) == 1)
    who = enemy[q, hit % 5]
    assert live[a[raw], who[raw]].all()
    lead = u["lead"][w]
    assert np.all(lead[raw] <= low[raw])
    personal = np.minimum(u["first"][w, m], u["first"][w, who])
    assert np.all(personal[raw] <= low[raw])
    dead = u["death"][w, m]
    shoot = u["shot"][w, m]
    kill = u["kill"][w, m, who]
    own_win = u["win"][w + m // 5]
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[u["absolute"][one], -1]
    now = np.c_[snap[a, m, :8], ready[a, m]]
    friend = np.c_[snap[a, k, :8], ready[a, k]]
    health = live[a] & side
    # Current team telemetry only. Both sides' alive counts are public.
    team = np.c_[
        np.ones(len(a)),
        m < 5,
        frame.seconds.to_numpy()[a] / 100,
        live[a].sum(1),
        health.sum(1),
        (health * snap[a, :, 5]).sum(1) / 100,
        (health * snap[a, :, 7]).sum(1) / 5000,
        (np.exp(-distance / 500) * ally).sum(1),
        np.exp(-distance[q, k] / 500),
    ]
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[u["absolute"][one]]
    np.testing.assert_allclose(pose[a, -1, m, :3], now[:, :3], atol=0.02)
    # Fill isolated parser gaps exclusively from the immediately
    # preceding frame. This touches none of the endpoints used for yaw.
    assert (pose[a, -13, m, 5] > 0).all()
    for i in range(1, 17):
        recover = (pose[:, i, :, 5] <= 0) & live
        pose[:, i][recover] = pose[:, i - 1][recover]
    own = pose[a, -13:, m]
    assert own.shape == (len(m), 13, 6)
    assert (own[:, :, 5] > 0).all()
    yaw = own[:, -5, 3]
    vec = snap[a, who, :3] - now[:, :3]
    target = sector(vec, yaw)
    orientation = sector(vec, own[:, -1, 3])
    z = competition(u, f)["competition"]
    y, _, extra = link_targets(u)
    np.testing.assert_array_equal(a[nom], u["a"])
    np.testing.assert_array_equal(m[nom], u["m"])
    np.testing.assert_array_equal(raw[nom] & (lead[nom] >= 64), u["clean"])
    return (
        dict(
            board=z,
            labels=y,
            extra=extra,
            frame=frame.iloc[a].reset_index(drop=True),
            r=r[a],
            tick=tick[a],
            group=group,
            folds=u["folds"],
            m=m,
            k=k,
            a=a,
            q=q,
            nom=nom,
            hidden=hidden,
            steady=lead >= 64,
            lead=lead,
            personal=personal,
            raw=raw,
            lag=low,
            who=who,
            out=hit < 5,
            dead=dead,
            kill=kill,
            shoot=shoot,
            win=own_win,
            team=team,
            own=own,
            friend=friend,
            now=now,
            yaw=yaw,
            sector=target,
            current=orientation,
            peer=pose[a, -13:, k],
        ),
        pose,
        r,
        tick,
    )


def reports(u, pose, r, tick):
    # Exclude listener's own steps. Mask every eight-tick bin with
    # another friendly step within range. Interpolate up to read only.
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 5] == 3) & (ev[:, 2] >= 0)]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    count = hi - lo
    a = np.repeat(np.arange(len(r)), count)
    idx = np.arange(len(a)) + (lo - count.cumsum() + count)[a]
    dt = ev[idx, 1] - tick[a]
    use = (dt >= -63) & (dt <= 0)
    src = ev[idx[use], 2]
    a, dt = a[use], dt[use]
    bins = (dt + 63) // 8
    low = 16 + dt // 8
    alpha = ((dt % 8) / 8).astype("f")[:, None, None]
    x = pose[a, low, :, :3] * (1 - alpha) + pose[a, np.minimum(low + 1, 16), :, :3] * alpha
    n = len(r)
    v = x[np.arange(len(src)), src, None] - x
    players = np.arange(10)
    distance = np.linalg.norm(v, axis=2)
    nearby = (distance <= 1100) & (src[:, None] != players)
    code = (a * 8 + bins)[:, None] * 10 + players
    friendly = src[:, None] // 5 == players // 5
    blocked = np.bincount(code[nearby & friendly], minlength=n * 80) > 0
    sel, listener = np.where(nearby & ~blocked[code])
    assert not friendly[sel, listener].any()

    def signal(p, w):
        az = pose[a[p], -5, w, 3]
        compass = sector(v[p, w], az)
        state = np.zeros((n, 10, 8, 4), bool)
        state[a[p], w, bins[p], compass] = True
        return state

    sample = signal(sel, listener)
    h, j = np.where(nearby & ~friendly)
    unmasked = signal(h, j)
    a0, m, k = u["a"], u["m"], u["k"]
    # Source-level identities never enter the features.
    early = (dt[sel] >= -31) & (dt[sel] <= -16)
    p, w = sel[early], listener[early]
    comp = sector(v[p, w], pose[a[p], -5, w, 3])
    emitter = np.zeros((n, 10, 10, 4), bool)
    emitter[a[p], w, src[p], comp] = True
    evidence = emitter[a0, m, u["who"]]
    u.update(report=sample[a0, m], ear=sample[a0, k], unmasked=unmasked[a0, m], emitter=evidence)


def design(u):
    q = u["q"]
    h = u["own"]
    m = h[:, -1]
    ally = u["peer"]
    f = u["friend"]
    yaw = u["yaw"]
    turn = wrap(m[:, 3] - yaw)
    mid = wrap(h[:, -3, 3] - yaw)
    post = wrap(m[:, 3] - h[:, -3, 3])
    old = wrap(yaw - h[:, -7, 3])

    def movement(x, first, last):
        delta = x[:, last, :3] - x[:, first, :3]
        rot = np.radians(wrap(x[:, last, 3] - x[:, first, 3]))
        a = np.radians(yaw)
        return np.c_[
            np.sin(rot),
            np.cos(rot),
            np.abs(np.sin(rot)),
            np.linalg.norm(delta, axis=1) / 100,
            (delta[:, 0] * np.cos(a) + delta[:, 1] * np.sin(a)) / 100,
            (delta[:, 1] * np.cos(a) - delta[:, 0] * np.sin(a)) / 100,
            delta[:, 2] / 100,
        ]

    def equip(p):
        return np.c_[
            p[:, 5] / 100,
            p[:, 6] / 100,
            p[:, 7] / 5000,
            p[:, 8] >= 4,
            p[:, 9].clip(0, 30) / 30,
            p[:, 9] <= 0,
            p[:, 10],
            p[:, 4] / 90,
        ]

    off = m[:, :2] - f[:, :2]
    yaw_delta = np.radians(f[:, 3] - yaw)
    here = sector(-off, yaw)
    history = np.c_[
        u["team"],
        equip(u["now"]),
        equip(f),
        np.eye(4)[here],
        np.sin(yaw_delta),
        np.cos(yaw_delta),
        movement(ally, -5, -1),
        movement(h, -7, -5),
        movement(h, -5, -3),
        movement(h, -3, -1),
        movement(h, -5, -1),
    ]

    def window(key):
        return u[key].reshape(len(q), 4, 2, 4).any(2)

    def code(angle):
        return ((angle + 45) % 360 // 90).astype(int) % 4

    signal = window("report")
    wrong = window("ear")
    unmasked = window("unmasked")
    prev, early, last = signal[:, 1], signal[:, 2], signal[:, 3]
    cue = early[:, 1] ^ early[:, 3]
    focus = np.where(early[:, 1], 1, 3)
    direction = code(turn)
    aligned = early[q, direction] & (direction != 0)
    first_stable = (np.abs(mid) < 12) & (np.abs(old) < 12)
    ordered = cue & first_stable
    u.update(
        turn=turn,
        prior=old,
        mid=mid,
        post=post,
        orient=direction,
        active=early,
        focus=focus,
        lateral=cue,
        aligned=aligned,
        ordered=ordered,
        agreed=ordered & (direction == focus),
    )
    counts = np.c_[signal.sum(2), u["report"].any(2).reshape(len(q), 4, 2).sum(2), np.eye(4)[direction]]
    direct = signal.reshape(len(q), 16)

    def change(event, rot):
        return np.eye(4)[code(rot), 1:] * event[:, 1:]

    def continuous(event, rot):
        rad = np.deg2rad(rot)
        signed = np.sin(rad)
        return np.c_[
            event[:, 1] * signed.clip(0), event[:, 3] * (-signed).clip(0), event[:, 2] * (1 - np.cos(rad)) * 0.5
        ]

    # One matrix of sufficient statistics, sliced to refit model variants.
    hand = np.c_[np.eye(4)[direction, 0] * early[:, 0], np.eye(4)[code(mid), 1:], np.eye(4)[code(old), 1:]]
    extra = dict(
        shift=change(early, turn),
        before=change(early, old),
        mid=change(early, mid),
        recent=change(last, turn),
        ear=change(wrong[:, 2], turn),
        stale=change(prev, turn),
        opposite=change(early, -turn),
        uncensored=change(unmasked[:, 2], turn),
        signed=continuous(early, turn),
        after=continuous(early, post),
        paired=continuous(early, post) + continuous(early, turn),
        wrong=wrong.reshape(len(q), 16),
        unmasked=unmasked.reshape(len(q), 16),
        prior=signal[:, :2].reshape(len(q), 8),
        latest=signal[:, 2:].reshape(len(q), 8),
    )
    common = np.c_[history, counts, direct, hand]
    n = history.shape[1]
    base = n + counts.shape[1]
    names = {
        name: np.arange(width)
        for name, width in [("motion", n), ("count", base), ("bearing", base + 16), ("add", common.shape[1])]
    }
    at = common.shape[1]
    for name, x in extra.items():
        names[name] = np.r_[
            names["count" if name in ("unmasked", "prior", "latest", "wrong") else "add"],
            np.arange(at, at + x.shape[1]),
        ]
        at += x.shape[1]
    return np.column_stack([common, *extra.values()]), names


def tasks(u):
    q = u["q"]
    raw = u["raw"]
    ok = raw & u["steady"]
    side = u["sector"]
    identity = u["emitter"][q, side]
    death = u["dead"] <= 320
    u.update(good=ok, match=identity & ok)

    def event(m, ang=side):
        return np.eye(4)[ang] * m[:, None]

    outcomes = dict(
        global_sector=event(ok),
        raw_sector=event(raw),
        half=event(raw & (u["lead"] >= 32)),
        personal=event(raw & (u["personal"] >= 64)),
        current=event(ok, u["current"]),
        sent=event(ok & u["out"]),
        received=event(ok & ~u["out"]),
        same=event(ok & identity),
        danger=event(ok & death),
        convert=event(ok & ~death & (u["kill"] <= 320)),
    )
    binary = dict(
        exchange=ok,
        emit=ok & identity,
        fire=u["steady"] & (u["shoot"] <= 192),
        loss=u["steady"] & death,
        dead=death,
        win=u["win"],
    )
    return np.column_stack([*outcomes.values(), *binary.values()]), list(outcomes), list(binary)


def fit(u, y, x, names):
    groups = u["group"]
    order = np.argsort(groups, kind="stable")
    blocks = np.split(order, np.searchsorted(groups[order], np.arange(1, groups.max() + 1)))
    xx = np.stack([x[g].T @ x[g] for g in blocks])
    xy = np.stack([x[g].T @ y[g] for g in blocks])
    bank = {panel: {} for panel in u["folds"]}
    hold = ["motion", "count", "bearing", "add", "shift", "wrong", "ear", "unmasked", "prior", "latest"]
    width = y.shape[1]
    for panel, folds in u["folds"].items():
        dims = width if panel == "strict" else 4
        for model, ix in names.items():
            if panel != "strict" and model not in hold:
                continue
            arr = np.zeros((len(groups), dims), dtype="f")
            z = np.ascontiguousarray(x[:, ix])
            reg = np.eye(len(ix)) * 70
            reg[0, 0] = 0
            a = xx[:, ix][:, :, ix]
            b = xy[:, ix, :dims]
            for tr, te in folds:
                w = np.linalg.solve(a[tr].sum(0) + reg, b[tr].sum(0))
                test = te[groups]
                arr[test] = z[test] @ w
            arr = arr.clip(0, 1)
            for start in range(0, min(40, dims), 4):
                mat = arr[:, start : start + 4]
                mat /= mat.sum(1, keepdims=True).clip(min=1)
            bank[panel][model] = arr
    return bank


def compare(u, y, tasks, binary, bank):
    rows = []
    first = alerts(u, 0, u["aligned"], np.abs(u["turn"]))
    scopes = dict(
        all=u["q"] >= 0,
        nominee=u["nom"],
        hidden=u["hidden"],
        lateral=u["lateral"],
        shifted=u["aligned"],
        step=u["active"].any(1),
        first=np.isin(u["q"], first),
    )
    pairs = [
        ("count", "motion"),
        ("bearing", "count"),
        ("shift", "add"),
        ("shift", "ear"),
        ("bearing", "wrong"),
        ("shift", "before"),
        ("shift", "mid"),
        ("shift", "recent"),
        ("shift", "stale"),
        ("shift", "opposite"),
        ("shift", "uncensored"),
        ("shift", "signed"),
        ("signed", "add"),
        ("after", "add"),
        ("paired", "add"),
        ("shift", "motion"),
        ("bearing", "unmasked"),
        ("latest", "prior"),
        ("bearing", "motion"),
    ]
    for split, models in bank.items():
        for i, test in enumerate(tasks + binary):
            if split != "strict" and i != 0:
                continue
            key = (
                slice(4 * i, 4 * i + 4)
                if i < len(tasks)
                else slice(4 * len(tasks) + i - len(tasks), 4 * len(tasks) + i - len(tasks) + 1)
            )
            obs = y[:, key]
            err = {}
            for a, p in models.items():
                gap = p[:, key] - obs
                err[a] = (gap**2).sum(1)
                if i < len(tasks):
                    err[a] += gap.sum(1) ** 2
            for a, b in pairs:
                if a not in models or b not in models:
                    continue
                if i >= 2 and (a, b) not in [
                    ("shift", "add"),
                    ("bearing", "count"),
                    ("shift", "motion"),
                    ("paired", "add"),
                ]:
                    continue
                gap = err[b] - err[a]
                for subset, mask in scopes.items():
                    if subset != "all" and (
                        split != "strict"
                        or i > 1
                        or (a, b) not in [("shift", "add"), ("bearing", "count"), ("shift", "ear"), ("paired", "add")]
                    ):
                        continue
                    events = obs[mask].sum()
                    rows.append(
                        dict(
                            test=test,
                            model=a,
                            ref=b,
                            split=split,
                            subset=subset,
                            n=mask.sum(),
                            events=events,
                            rate=events / mask.sum(),
                            expected=models[a][mask, key].sum() / mask.sum(),
                            err=err[a][mask].mean(),
                            prev=err[b][mask].mean(),
                            gain=gap[mask].mean(),
                            **stats(u["frame"] if subset == "all" else u["frame"][mask], gap[mask]),
                        )
                    )
    return rows


def helper(u, x, cols):
    # Reload no forecasts. Exactly Monazite's designated nearest ally,
    # labels, sample weights, penalty and overlapping development folds.
    n = u["nom"]
    geometry = u["board"]
    y = u["labels"]
    group = u["group"][n]
    names = ["action", "other", "join", "death", "danger", "trade", "win"]
    outcomes = np.column_stack([y[:, :5]] + [y[:, 20 + u["extra"].index(key)] for key in names])
    bank = {split: {} for split in u["folds"]}
    for name in ["motion", "count", "bearing", "shift", "wrong", "spectator", "plus", "rich_count", "rich_bearing"]:
        if name == "spectator":
            data = geometry
        elif name in ("plus", "rich_count", "rich_bearing"):
            tag = {"plus": "shift", "rich_count": "count", "rich_bearing": "bearing"}[name]
            # Keep geometry and all anonymous movement terms. Drop duplicate intercept.
            data = np.c_[geometry, x[n][:, cols[tag][1:]]]
        else:
            data = x[n][:, cols[name]]
        result = ridge(
            np.ascontiguousarray(data, dtype=float), outcomes, np.ones(len(y), bool), group, u["folds"], 40, True
        )
        for split, p in result.items():
            p = p.clip(0.00001, 0.99999)
            p[:, :5] /= p[:, :5].sum(1, keepdims=True)
            bank[split][name] = p
    rows = []
    pairs = [
        ("count", "motion"),
        ("bearing", "count"),
        ("bearing", "wrong"),
        ("shift", "bearing"),
        ("spectator", "shift"),
        ("plus", "spectator"),
        ("rich_bearing", "rich_count"),
        ("plus", "rich_bearing"),
    ]
    for split, models in bank.items():
        for a, b in pairs:
            for at, target in enumerate(["link"] + names):
                if split != "strict" and target not in ("link", "death", "other", "win"):
                    continue
                col = slice(0, 5) if at == 0 else slice(4 + at, 5 + at)
                actual = outcomes[:, col]
                p = models[a][:, col]
                loss = ((p - actual) ** 2).sum(1)
                prev = ((models[b][:, col] - actual) ** 2).sum(1)
                rate = (1 - actual[:, 4]) if at == 0 else actual.ravel()
                exp = (1 - p[:, 4]) if at == 0 else p.ravel()
                rows.append(
                    dict(
                        test=target,
                        subset="helper",
                        split=split,
                        model=a,
                        ref=b,
                        n=len(y),
                        events=rate.sum(),
                        rate=rate.mean(),
                        expected=exp.mean(),
                        err=loss.mean(),
                        prev=prev.mean(),
                        gain=(prev - loss).mean(),
                        **stats(u["frame"][n], prev - loss),
                    )
                )
    return rows


def movement(u):
    q = u["q"]
    cue = u["focus"]
    turn = u["turn"]
    orient = u["orient"]
    hit = (u["sector"] == cue) & u["raw"]
    source = u["emitter"][q, cue] & hit
    clean = hit & u["steady"]
    prompts = dict(
        raw=hit,
        source=source,
        global_sector=clean,
        emitter=clean & source,
        fire=u["steady"] & (u["shoot"] <= 192),
        incoming=clean & ~u["out"],
        death=u["dead"] <= 320,
        win=u["win"],
    )
    rows = []
    use = u["ordered"]
    held = np.abs(turn) < 12
    behind = orient == cue
    wrong = orient == 4 - cue
    left = turn * np.where(cue == 1, 1, -1)
    slight = (left >= 12) & (left < 45)
    for key, m in [("held", held), ("toward", behind), ("away", wrong), ("small", slight)]:
        s = use & m
        for name, value in prompts.items():
            rows.append(
                dict(
                    test=name,
                    subset="stable",
                    model=key,
                    split="descriptive",
                    n=s.sum(),
                    events=value[s].sum(),
                    rate=value[s].mean(),
                )
            )
    # Hold the last 0.5 s of prior motion and step history comparable.
    v = np.linalg.norm(u["own"][:, -5, :3] - u["own"][:, -3, :3], axis=1)
    count = u["report"][q, 4, cue].astype(int) + u["report"][q, 5, cue].astype(int)
    cell = np.column_stack(
        [u["m"] < 5, v > 20, u["report"][q, :4, cue].any(1), count >= 2, u["report"][:, 4:6].any(1).sum(1) > 1]
    )
    for name, s in [("toward", behind), ("small", slight), ("away", wrong)]:
        idx = np.flatnonzero(use & (held | s))
        rows.extend(strata(u, idx, cell[idx], prompts, [(name, s)]))
    for label, m in [
        ("success", use & behind & source & clean),
        ("miss", use & behind & ~hit),
        ("partial", use & slight & clean & source),
    ]:
        for j in np.flatnonzero(m)[:2]:
            show(u, j, label)
    return rows


def show(u, j, label):
    rec = u["frame"].iloc[j]
    print(
        label,
        rec.demo,
        rec["round"],
        u["r"][j],
        u["tick"][j],
        rec.seconds,
        slot(u["m"][j]),
        "friend",
        slot(u["k"][j]),
        "who",
        slot(u["who"][j] if u["raw"][j] else -1),
        "source",
        u["match"][j],
        "head",
        np.round(u["own"][j, [-7, -5, -3, -1], 3], 1),
        "steps",
        np.argwhere(u["report"][j]).tolist(),
        "side",
        u["sector"][j],
        "first",
        u["lead"][j],
        "shot",
        u["shoot"][j],
        "lag",
        u["lag"][j],
        "out",
        u["out"][j],
        "dead",
        u["dead"][j],
        "win",
        u["win"][j],
    )


def strata(t, idx, cell, tasks, contrasts):
    rows = []
    source = pd.factorize(pd.MultiIndex.from_arrays(cell.T))[0]
    n = source.max() + 1
    series = pd.factorize(t["frame"].series[idx])[0]
    m = series.max() + 1
    rng = np.random.default_rng(834)
    w = np.vstack([np.ones(m), rng.multinomial(m, np.ones(m) / m, 2000)])

    def counts(values):
        a = np.zeros((m, n))
        np.add.at(a, (series, source), values)
        return w @ a

    for name, direction in contrasts:
        take = direction[idx]
        yes, no = counts(take), counts(~take)
        denom = (yes + no).clip(min=1)
        effective = (yes * no / denom).sum(1)
        valid = (yes[0] * no[0] > 0)[source]
        for key, s in tasks.items():
            a = (counts(take & s[idx]) * no / denom).sum(1) / effective
            b = (counts(~take & s[idx]) * yes / denom).sum(1) / effective
            interval = np.quantile(a - b, [0.025, 0.975])
            rows.append(
                dict(
                    test=key,
                    model=name,
                    ref="unchanged",
                    subset="matched",
                    split="descriptive",
                    n=valid.sum(),
                    turned=(valid & take).sum(),
                    rate=a[0],
                    expected=b[0],
                    gain=a[0] - b[0],
                    series_low=interval[0],
                    series_high=interval[1],
                )
            )
    return rows


def review(u, bank):
    q = u["q"]
    rows = []
    p = bank["strict"]
    # Fix listener and clock, then compare the suggested sectors. No
    # model can choose a new listener to gain extra correct answers.
    for key in ["motion", "count", "bearing", "shift", "wrong", "unmasked"]:
        arr = p[key][:, :4]
        pred = arr.argmax(1)
        score = arr[q, pred]
        target = u["good"] & (u["sector"] == pred)
        top = np.zeros(int(u["r"].max()) + 1)
        np.maximum.at(top, u["r"], score)
        limit = np.partition(top, -100)[-100]
        for level in [0.04, 0.06, 0.08, 0.10, 0.15, limit]:
            ix = alerts(u, 0, score >= level, score)
            if len(ix) < 5:
                continue
            hit = ix[target[ix]]
            base = p["count"][ix, :4].argmax(1)
            simpler = (u["sector"][ix] == base) & u["good"][ix]
            gap = target[ix].astype(float) - simpler
            row = dict(
                test="global_sector",
                model=key,
                ref="count",
                split="strict",
                subset="budget100" if level == limit else "alert",
                n=len(ix),
                threshold=level,
                events=len(hit),
                rate=target[ix].mean(),
                expected=score[ix].mean(),
                prev=simpler.mean(),
                gain=gap.mean(),
                same_source=u["match"][hit].sum(),
                too_fast=(~u["steady"][ix]).sum(),
                dead=(u["dead"][hit] <= 320).sum(),
                fired=u["out"][hit].sum(),
                **stats(u["frame"].iloc[ix], gap),
            )
            if len(hit):
                row.update(lead=np.median(u["lead"][hit]) / 64, damage=np.median(u["lag"][hit]) / 64)
            rows.append(row)
            if key == "bearing" and level == 0.06:
                alt = p["count"][:, :4].argmax(1)
                for tag, s in [
                    ("named", target & u["match"] & (pred != alt)),
                    ("wrong", u["good"] & ~target),
                    ("early", ~u["steady"]),
                ]:
                    a = ix[s[ix]]
                    if len(a):
                        j = a[score[a].argmax()]
                        print(key, level, tag, "prediction", pred[j], round(float(score[j]), 3), "count", alt[j])
                        show(u, j, tag)
    return rows


def common(u, bank):
    # Freeze pause when any competing rule first crosses a threshold.
    # Let each select one player and quadrant on that exact snapshot.
    p = bank["strict"]
    q = u["q"]
    n = u["a"].max() + 1
    first = np.flatnonzero(np.r_[True, np.diff(u["a"]) != 0])
    assert len(first) == n
    rows = []
    for a, b in [("bearing", "count"), ("bearing", "wrong"), ("shift", "add"), ("shift", "bearing")]:

        def pick(name):
            mat = p[name][:, :4]
            sector = mat.argmax(1)
            score = mat[q, sector]
            peak = np.maximum.reduceat(score, first)
            best = np.minimum.reduceat(np.where(peak[u["a"]] == score, q, len(q)), first)
            correct = (u["sector"] == sector) & u["good"]
            return best, peak, correct, sector

        pick1, v, hit, side = pick(a)
        pick2, w, ref, _ = pick(b)
        top = np.maximum(v, w)
        for threshold in [0.04, 0.06, 0.08, 0.10, 0.12]:
            ix = alerts(u, 0, top[u["a"]] >= threshold, top[u["a"]])
            if len(ix) < 10:
                continue
            index = u["a"][ix]
            j, k = pick1[index], pick2[index]
            yes, no = hit[j], ref[k]
            gain = yes.astype(float) - no
            rows.append(
                dict(
                    test="global_sector",
                    model=a,
                    ref=b,
                    subset="common",
                    split="strict",
                    threshold=threshold,
                    n=len(ix),
                    events=yes.sum(),
                    rate=yes.mean(),
                    prev=no.mean(),
                    expected=v[index].mean(),
                    new_player=(j != k).sum(),
                    change=(yes & ~no).sum(),
                    fix_listener=(yes.astype(float) - ref[j]).mean(),
                    nonfront=(yes & (side[j] != 0)).sum(),
                    too_fast=(u["lead"][j] < 64).sum(),
                    gain=gain.mean(),
                    **stats(u["frame"].iloc[j], gain),
                )
            )
    return rows


def main():
    u, p, r, t = samples()
    reports(u, p, r, t)
    del p
    y, names, extra = tasks(u)
    x, cols = design(u)
    print("shape", x.shape, y.shape, names, extra, flush=True)
    rows = helper(u, x, cols)
    print("helper", len(rows), flush=True)
    bank = fit(u, y, x, cols)
    rows.extend(compare(u, y, names, extra, bank))
    rows.extend(movement(u))
    rows.extend(review(u, bank))
    rows.extend(common(u, bank))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "euclasecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            table.subset.eq("all") & table.test.eq("global_sector") & table.split.eq("strict"),
            ["model", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
