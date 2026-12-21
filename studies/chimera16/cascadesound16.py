"""After a teammate dies, where do the other four turn?

Development replays with a unique opposing firearm death as first death
and all nine remaining players still alive 32 ticks later. This selects
against immediate trades. Aiming change means cosine gain from yaw alone
toward the killer's fixed position at tick 0 or the victim's last position
at tick -1. Freeze the helper origin at tick 0 for both retrospective
and response intervals. Sight approximates static rays, smoke, <=50 degree
angle and flash state at ticks 0, 16 and 32. Sounds are demo emissions;
perception, comms and intent are unknown. Pre/post is descriptive.

At +32 forecast the first unique firearm damage link between the killer
and the four helpers in ticks +33..128. Ties and absent or truncated
events score as none. Control current aim against prior turns and cyclic
reassignment. Fit without either test team, event or map. Resample whole
series with fixed forecasts. Intervals are pointwise, exploratory.
Lateral means 60..120 degrees off the helper's yaw at death. Clean
excludes sampled sight of the killer and own gunfire, gun damage dealt
or received at -31..+32. Step is horizontal displacement projected on
the frozen killer bearing. Prior_step marks a killer step emission at
-32..0, range <=1500 at death, on demos with step messages.
No_step excludes demos missing this channel. First_shot
requires killer discharge on tick 0 after 64 ticks of own silence.
Comparison intervals are -32..0, -64..-32 and 0..16 vs 16..32 ticks.

Context contains motion, activity, starting facing and sight; state adds
current two-way aim. Static adds bilateral walls and smoke indicators.
Forward and motion add projected movement to state and static respectively.
Helper and killer move only one actor. Back reverses movement and peer
borrows it from a live teammate. The projections are static mesh probes,
not forecasts of unobstructed paths. Call gain is observed minus forecast.
Budget gains count extra timely correct calls per eligible round vs state
ranked on any lead, holding the retrospective number of calls fixed.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from exactrole16 import read
from fusehunt16 import fit
from history16 import OUT, development
from rotateroute16 import bootstrap


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / norm(v)[..., None].clip(min=1)


def dot(u, v):
    return (u * v).sum(-1)


def forward(p):
    theta = np.deg2rad(p[..., 3])
    return np.stack([np.cos(theta), np.sin(theta)], -1)


def events(z, ix):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(ix)
    first = np.full((n, 10, 2), 999)
    prior = np.zeros((n, 10, 4), bool)
    for q, h in enumerate(ix):
        r, tick, k = z["r"][h], z["tick"][h], z["killer"][h]
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, when, a, b, gun, kind, hp = log[lo:hi].T
        lag = when - tick
        hit = (kind == 0) & (gun == 1) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        shot = (kind == 2) & (gun == 1) & (a >= 0)
        for col, take in enumerate(
            (
                shot & (lag >= -64) & (lag < 0),
                shot & (lag == 0),
                (kind == 3) & (a >= 0) & (lag >= -32) & (lag <= 0),
                shot & (lag > 0) & (lag <= 32),
            )
        ):
            prior[q, a[take], col] = True
        future = hit & (lag > 32) & (lag <= 128)
        for c, (who, foe) in enumerate(((a, b), (b, a))):
            use = future & (foe == k)
            np.minimum.at(first[q, :, c], who[use], lag[use])
    return first, prior


def samples():
    with np.load(OUT / "exactgrid-local.npz") as f:
        z = dict(f)
    t = read()
    tip = np.flatnonzero(t["age"] == 32)
    ix = t["g"][tip]
    r = t["r"][tip]
    np.testing.assert_array_equal(r, z["r"][ix])
    rows = np.arange(len(r))
    k = t["k"][tip]
    v = t["v"][tip]
    j = v[:, None] // 5 * 5 + np.arange(5)
    j = j[j != v[:, None]].reshape(len(r), 4)
    mark = []
    for cut in (0, 16, 32):
        sid = np.flatnonzero((t["age"] == cut) & np.isin(t["g"], ix))
        np.testing.assert_array_equal(t["g"][sid], ix)
        mark.append(sid)
    marks = np.stack(mark, 1)
    col = np.searchsorted(z["offsets"], [-64, -32, -1, 0, 16, 32])
    past = z["x"][ix[:, None], col]
    assert z["present"][ix[:, None], col].all()
    first, prior = events(z, ix)
    q = np.repeat(rows, 4)
    group = j.ravel()
    killer = k[q]
    own = past[q, :, group]
    origin = own[:, 3, :2]
    aim = forward(own)
    point = past[q, 3, killer, :2]
    dead = past[q, 2, v[q], :2]
    ray = unit(point - origin)
    marker = unit(dead - origin)
    dist = norm(past[q, 3, killer, :3] - own[:, 3, :3])
    gap = norm(past[q, 2, v[q], :3] - own[:, 3, :3])
    align = dot(aim, ray[:, None])
    ally = dot(aim, marker[:, None])
    turn = align[:, 5] - align[:, 3]
    lag = align[:, 3] - align[:, 1]
    older = align[:, 1] - align[:, 0]
    step = dot(own[:, 5, :2] - origin, ray)
    oldstep = dot(origin - own[:, 1, :2], ray)
    # Cyclic decoy on the killer's side; no guarantee it was silent.
    other = killer // 5 * 5 + (killer + 1) % 5
    fake = unit(past[q, 3, other, :2] - origin)
    spoof = dot(aim[:, 5] - aim[:, 3], fake)
    split = dot(marker, ray) < 0.5
    lateral = abs(align[:, 3]) <= 0.5
    slot = marks[q]
    left = group[:, None]
    right = killer[:, None]
    openray = t["wall"][slot, left, right] & ~t["smoke"][slot, left, right]
    angle = t["angle"][slot, left, right]
    back = t["angle"][tip[q], killer, group]
    exposed = openray & (angle <= 50) & (t["flash"][slot, left] <= 0)
    burst = t["cues"][tip[q], :, group]
    untouched = ~burst[:, :, [0, 2, 3]].any((1, 2))
    recent = prior[q, killer].copy()
    step_present = np.load(OUT / "demosound-local.npz")["available"][r[q]]
    hidden = ~exposed.any(1)
    near = dist <= 1500
    clean = hidden & untouched
    fresh = ~recent[:, 0] & recent[:, 1]
    # Label and lead are strictly after +32.
    lagged = first[rows[:, None], j]
    delay = lagged.min((1, 2))
    ties = (lagged == delay[:, None, None]) & (delay[:, None, None] <= 128)
    unique = ties.sum((1, 2)) == 1
    target = ties & unique[:, None, None]
    label = target.any(2)
    outcome = dict(
        hit=label.ravel(), outgoing=target[:, :, 0].ravel(), incoming=target[:, :, 1].ravel(), delay=delay[q] - 32
    )
    earlier_ray = unit(past[q, 1, killer, :2] - own[:, 1, :2])
    old_align = dot(aim, earlier_ray[:, None])
    old_dist = norm(past[q, 1, killer, :3] - own[:, 1, :3])
    now_match = np.c_[align[:, 3], lag, np.log(dist.clip(min=1)), norm(own[:, 3, :2] - own[:, 1, :2])]
    old_match = np.c_[
        old_align[:, 1],
        old_align[:, 1] - old_align[:, 0],
        np.log(old_dist.clip(min=1)),
        norm(own[:, 1, :2] - own[:, 0, :2]),
    ]
    # Alternative living enemies that did not fire in [-64,+32] and
    # occupy a distinct bearing with similar initial yaw and range.
    alt = past[q, 3, :, :3] - own[:, 3, None, :3]
    alt_ray = unit(alt[:, :, :2])
    ratio = abs(np.log(norm(alt).clip(min=1) / dist[:, None].clip(min=1)))
    diff = abs(dot(alt_ray, aim[:, 3, None]) - align[:, 3, None])
    candidates = (np.arange(10) // 5 == killer[:, None] // 5) & (np.arange(10) != killer[:, None])
    candidates &= (
        ~prior[q][:, :, [0, 1, 3]].any(2) & (ratio <= np.log(2)) & (diff <= 0.25) & (dot(alt_ray, ray[:, None]) < 0.866)
    )
    wrong = np.where(candidates, ratio + diff, np.inf).argmin(1)
    decoy = dot(aim[:, 5] - aim[:, 3], alt_ray[np.arange(len(q)), wrong])
    equal = split & (abs(align[:, 3] - ally[:, 3]) <= 0.25) & clean
    info = dict(
        now_match=now_match,
        old_match=old_match,
        matched_lag=old_align[:, 3] - old_align[:, 1],
        matched=candidates.any(1),
        decoy=decoy,
        equal=equal,
        r=r,
        q=q,
        j=group,
        k=killer,
        near=near,
        clean=clean,
        hidden=hidden,
        side=v[q] < 5,
        fresh=fresh,
        continued=recent[:, 3],
        foot=recent[:, 2],
        step_present=step_present,
        split=split,
        lateral=lateral,
        turn=turn,
        lag=lag,
        older=older,
        step=step,
        oldstep=oldstep,
        marker=ally[:, 5] - ally[:, 3],
        early=align[:, 4] - align[:, 3],
        late=align[:, 5] - align[:, 4],
        spoof=spoof,
        alignment=align[:, 3],
        steady=(abs(lag) < 0.1),
        **outcome,
    )
    # Candidate context through +32. Firing, steps and damage over past two bins.
    x = t["now"][tip[q], group]
    zf = t["now"][tip[q], killer]
    separation = norm(x[:, :3] - zf[:, :3])
    common = np.c_[
        group < 5,
        zf[:, 13],
        x[:, 5:8],
        zf[:, 5],
        x[:, 8] > 0,
        x[:, 9],
        zf[:, 8] > 0,
        zf[:, 9],
        dist,
        gap,
        np.exp(-separation / 700),
        openray,
        exposed.any(1),
        np.log1p(burst.reshape(len(q), -1)),
        recent,
        t["flash"][tip[q], group],
        norm(own[:, 5, :2] - origin),
        step,
        oldstep,
        align[:, 3],
        norm(aim[:, 5] - aim[:, 3]),
    ]
    a = np.exp(-angle[:, -1] / 16)
    b = np.exp(-back / 16)
    # Deliberately separate signed turn change from current alignment.
    state = np.c_[common, a, b, a * b, a * openray[:, -1], b * openray[:, -1]]

    def add(base, u):
        return np.c_[base, u, u * lateral, u * clean, u * near]

    forms = dict(
        context=common,
        turn=add(common, turn),
        state=state,
        actual=add(state, turn),
        lag=add(state, lag),
        wrong=add(state, np.roll(turn.reshape(-1, 4), 1, axis=1).ravel()),
        victim=add(state, info["marker"]),
    )
    # exactfield16 tests short steps with meshes frozen at +32. Keep both
    # eye-to-body directions and account for which participant moved.
    ids = 100 * t["e"] + 10 * t["i"] + t["j"]

    def paths(i, l):
        keys = 100 * tip[q] + 10 * i + l
        idx = np.searchsorted(ids, keys)
        np.testing.assert_array_equal(ids[idx], keys)
        return t["options"][idx]

    grid = paths(group, killer) | paths(killer, group)[:, :, :, [1, 0, 2]]

    here = t["wall"][tip[q], group, killer]
    reverse = t["wall"][tip[q], killer, group]
    smoke = t["smoke"][tip[q], killer, group]
    blocked = ~(here | reverse)
    static = np.c_[state, here, reverse, smoke, here * a, reverse * b, (here | reverse) * a * b]

    def routes(p, base=state):
        candidate = p.any((1, 2))
        return np.c_[
            base,
            p.any(1),
            p.any(2),
            candidate * a,
            candidate * b,
            candidate * a * b,
            candidate * np.exp(-separation / 700),
        ]

    forms["forward"] = routes(grid[:, 0])
    forms["back"] = routes(grid[:, 1])
    forms["peer"] = routes(grid[:, 2])
    forms["side"] = routes(grid[:, 3:].any(1))
    forms["both"] = np.c_[forms["forward"], forms["side"][:, state.shape[1] :]]
    forms["both_turn"] = add(forms["both"], turn)
    forms["static"] = static
    forms["motion"] = routes(grid[:, 0], static)
    forms["helper"] = routes(grid[:, 0, :, :1], static)
    forms["killer"] = routes(grid[:, 0, :, 1:2], static)
    forms["short"] = routes(grid[:, 0, :2], static)
    info["blocked"] = blocked
    info["projects"] = grid[:, 0].any((1, 2))

    return forms, info


def matches(d, z):
    """Match start geometry and pretrend to another round from the same
    demo, observer side fixed. The control interval is [-32,0] centered
    on that earlier killer position. Reuse allowed within demo only."""
    rows = d.iloc[z["r"][z["q"]]]
    demo = rows.groupby(["series", "demo"]).ngroup().to_numpy()
    a, b = z["now_match"], z["old_match"]
    pairs = []
    for group in np.unique(demo):
        use = demo == group
        donors = np.flatnonzero(use & (abs(b[:, 0]) <= 0.5))
        for j in np.flatnonzero(use & z["lateral"]):
            pool = donors[(z["side"][donors] == z["side"][j]) & (z["q"][donors] != z["q"][j])]
            gap = abs(b[pool] - a[j]) / [0.25, 0.20, np.log(2), 80]
            ok = (gap <= 1).all(1)
            if ok.any():
                pairs.append((j, pool[ok][norm(gap[ok]).argmin()]))
    return np.array(pairs).T


def comparisons(d, z, rows):
    pop = z["r"][z["q"]]
    lat = z["lateral"]
    near = z["near"]
    clean = z["clean"]
    steady = z["steady"]
    fresh = z["fresh"]
    scopes = dict(
        all=pop >= 0,
        lateral=lat,
        hidden_clean=lat & clean,
        projected=z["blocked"] & z["projects"],
        no_line=z["blocked"] & ~z["projects"],
        steady=lat & steady & clean,
        T=lat & z["side"],
        CT=lat & ~z["side"],
        near=lat & near,
        far=lat & ~near,
        first_shot=lat & fresh,
        other_shot=lat & ~fresh,
        continued=lat & z["continued"],
        stopped=lat & ~z["continued"],
        prior_step=lat & near & z["foot"] & z["step_present"],
        no_step=lat & near & ~z["foot"] & z["step_present"],
        separated=z["split"] & clean,
        separated_lateral=z["split"] & clean & lat,
        silent_decoy=z["matched"],
        equal_victim=z["equal"],
    )
    for name, sel in scopes.items():
        use = np.flatnonzero(sel)
        if len(use) < 20:
            continue
        stats = bootstrap(d, pop[sel])
        info = dict(
            scope=name,
            n=len(use),
            rounds=len(np.unique(z["q"][sel])),
            toward=(z["turn"][sel] >= 0.15).mean(),
            away=(z["turn"][sel] <= -0.15).mean(),
            hit=z["hit"][sel].mean(),
            outgoing=z["outgoing"][sel].mean(),
            incoming=z["incoming"][sel].mean(),
        )
        for key, ref in [
            ("turn", "lag"),
            ("turn", "older"),
            ("turn", "marker"),
            ("turn", "spoof"),
            ("step", "oldstep"),
            ("early", "late"),
            ("turn", "decoy"),
        ]:
            if (ref == "decoy") != (name == "silent_decoy"):
                continue
            a = z[key][sel]
            b = z[ref][sel]
            rows.append(
                dict(**info, kind="change", model=key, base=ref, score=a.mean(), reference=b.mean(), **stats(a - b))
            )
    idx, control = matches(d, z)
    for key, m in dict(
        lateral=np.ones(len(idx), bool),
        steady=z["steady"][idx],
        first_shot=z["fresh"][idx],
        T=z["side"][idx],
        CT=~z["side"][idx],
    ).items():
        i, j = idx[m], control[m]
        stats = bootstrap(d, pop[i])
        for label, a, b in (
            ("turn", z["turn"][i], z["matched_lag"][j]),
            ("pretrend", z["now_match"][i, 1], z["old_match"][j, 1]),
            ("start", z["now_match"][i, 0], z["old_match"][j, 0]),
        ):
            rows.append(
                dict(
                    scope=key,
                    n=len(i),
                    rounds=len(np.unique(z["q"][i])),
                    kind="matched",
                    model=label,
                    base="prior_round",
                    score=a.mean(),
                    reference=b.mean(),
                    **stats(a - b),
                )
            )


def nonfatal(d, z, rows):
    """Matched damage controls observed by the 8 Hz historical pose grid.
    In each regular window consider the first opposing firearm injury
    32..95 ticks before the snapshot. Sample at the first 8 Hz grid point
    at or after it (0..7 ticks late); all ten must survive 32 ticks beyond
    that pose. Match within demo and side, in different rounds. This
    subsamples nonfatal injuries and does not control for every confound.
    """
    start = np.empty(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        limits = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        start[ix] = limits[d["round"].to_numpy(int)[ix] - 1, 0]
    clock = start + 64 * d.seconds.to_numpy(int)
    log = np.load(OUT / "popfire-local.npz")["events"]
    _, _, a, b, gun, kind, damage = log.T
    events = log[(kind == 0) & (gun == 1) & (damage > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)]
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    controls = []
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        u, v = np.searchsorted(events[:, 0], [ix.min(), ix.min() + 1])
        data = events[u:v]
        delay = clock[ix, None] - data[:, 1]
        for q in np.flatnonzero(((delay >= 32) & (delay < 96)).any(1)):
            usable = (delay[q] >= 32) & (delay[q] < 96)
            first = usable.argmax()
            k, v = data[first, 2:4]
            if np.any(data[data[:, 1] == data[first, 1], 2:4] != [k, v]):
                continue
            r = ix[q]
            offset = 16 - delay[q, first] // 8
            if (pose[r, offset + 4, :, 5] > 0).all():
                controls.extend((r, offset, k, j) for j in range(v // 5 * 5, v // 5 * 5 + 5) if j != v)
    r, offset, k, j = np.array(controls).T
    x = pose[r, offset, j]
    past = pose[r, offset - 4, j]
    after = pose[r, offset + 4, j]
    source = pose[r, offset, k]
    ray = unit(source[:, :2] - x[:, :2])
    current = dot(forward(x), ray)
    response = dot(forward(after), ray) - current
    features = np.c_[
        current,
        current - dot(forward(past), ray),
        np.log(norm(source[:, :3] - x[:, :3]).clip(min=1)),
        norm(x[:, :2] - past[:, :2]),
    ]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    anchors = z["r"][z["q"]]
    for scope in ("all", "lateral"):
        # Start with the smaller nonfatal sample to limit control reuse.
        pairs = []
        for m, ref in enumerate(features):
            choices = (demo[anchors] == demo[r[m]]) & (rd[anchors] != rd[r[m]]) & (z["side"] == (j[m] < 5))
            if scope == "lateral":
                if abs(ref[0]) > 0.5:
                    continue
                choices &= z["lateral"]
            ids = np.flatnonzero(choices)
            gap = abs(z["now_match"][ids] - ref) / [0.25, 0.20, np.log(2), 80]
            ok = (gap <= 1).all(1)
            if ok.any():
                pairs.append((ids[ok][norm(gap[ok]).argmin()], m))
        if len(pairs) < 20:
            continue
        i, l = np.array(pairs).T
        stats = bootstrap(d, anchors[i])
        for name, a, b in (
            ("turn", z["turn"][i], response[l]),
            ("pretrend", z["now_match"][i, 1], features[l, 1]),
            ("start", z["now_match"][i, 0], features[l, 0]),
        ):
            rows.append(
                dict(
                    kind="matched",
                    scope=scope,
                    base="nonfatal",
                    model=name,
                    n=len(i),
                    rounds=len(np.unique(anchors[i])),
                    control_rounds=len(np.unique(rd[r[l]])),
                    score=a.mean(),
                    reference=b.mean(),
                    **stats(a - b),
                )
            )


def forecasts(d, x, z, rows):
    r = z["r"]
    group = z["q"]
    label = z["hit"].astype(float)[:, None]
    pred = {k: np.zeros((len(r), 4)) for k in x}
    seen = np.zeros(len(r), bool)
    for a, b in partners(d, r, 0, "both", True):
        assert not seen[b].any()
        seen[b] = True
        for k, v in x.items():
            pred[k][b] = fit(v, label, group, a, b).reshape(-1, 4)
    assert seen.all()
    y = label.reshape(-1, 4)

    def full(v):
        return np.c_[v, 1 - v.sum(1)]

    jump = {k: ((full(v) - full(y)) ** 2).sum(1) for k, v in pred.items()}
    scopes = dict(
        all=r >= 0,
        blocked=z["blocked"].reshape(-1, 4).all(1),
        all_clean=z["clean"].reshape(-1, 4).all(1),
        lateral=z["lateral"].reshape(-1, 4).any(1),
    )
    for name, m in scopes.items():
        stats = bootstrap(d, r[m])
        for key, base in [
            ("turn", "context"),
            ("state", "context"),
            ("actual", "state"),
            ("actual", "wrong"),
            ("actual", "lag"),
            ("actual", "victim"),
            ("forward", "state"),
            ("forward", "back"),
            ("forward", "peer"),
            ("side", "state"),
            ("both", "forward"),
            ("both", "state"),
            ("both_turn", "both"),
            ("motion", "static"),
            ("helper", "static"),
            ("killer", "static"),
            ("motion", "helper"),
            ("motion", "killer"),
            ("motion", "short"),
        ]:
            a, b = jump[key][m], jump[base][m]
            rows.append(
                dict(
                    kind="brier",
                    scope=name,
                    model=key,
                    base=base,
                    n=m.sum(),
                    score=a.mean(),
                    reference=b.mean(),
                    **stats(b - a),
                )
            )
    q = np.arange(len(r))
    for key in ("context", "state", "actual", "forward", "both"):
        v = pred[key]
        j = 4 * q + v.argmax(1)
        for name, m in dict(all=r >= 0, clean=z["clean"][j]).items():
            for threshold in (0.1, 0.2):
                take = m & (v.max(1) >= threshold)
                if take.sum() < 20:
                    continue
                pick = j[take]
                truth = z["hit"][pick]
                score = v[take].max(1)
                delay = z["delay"][pick]
                rows.append(
                    dict(
                        kind="call",
                        scope=name,
                        model=key,
                        n=len(pick),
                        cut=threshold,
                        hits=truth.sum(),
                        score=truth.mean(),
                        reference=score.mean(),
                        outgoing=z["outgoing"][pick].mean(),
                        incoming=z["incoming"][pick].mean(),
                        lead_half=(truth & (delay >= 32)).sum(),
                        lead_one=(truth & (delay >= 64)).sum(),
                        **bootstrap(d, r[take])(truth - score),
                    )
                )


def warning(d, x, z, rows):
    """Same observation horizon. Timely scores target edges at +64..128;
    earlier contacts now count as failures. Equal budget is retrospective.
    """
    r = z["r"]
    group = z["q"]
    y = z["hit"]
    late = y & (z["delay"] >= 32)
    labels = np.stack([y, late], 1)
    raw = {key: np.zeros((len(r), 4, 2)) for key in ("state", "forward", "both")}
    for a, b in partners(d, r, 0, "both", True):
        for key, p in raw.items():
            p[b] = fit(x[key], labels, group, a, b).reshape(-1, 4, 2)
    for budget in (100, 250, 500):
        baseline = np.zeros(len(r), bool)
        for key, v in raw.items():
            for i, goal in enumerate(("any", "timely")):
                score = v[:, :, i].max(1)
                chosen = 4 * np.arange(len(r)) + v[:, :, i].argmax(1)
                which = np.argsort(-score, kind="stable")[:budget]
                pick = chosen[which]
                correct = np.zeros(len(r), bool)
                correct[which] = late[pick]
                if key == "state" and i == 0:
                    baseline = correct
                rows.append(
                    dict(
                        kind="budget",
                        scope=goal,
                        model=key,
                        base="state_any",
                        n=budget,
                        score=labels[pick, i].mean(),
                        reference=score[which].mean(),
                        hits=y[pick].sum(),
                        lead_half=correct.sum(),
                        lead_one=(y[pick] & (z["delay"][pick] >= 64)).sum(),
                        **bootstrap(d, r)(correct.astype(float) - baseline),
                    )
                )


def main():
    d = development()[0]
    forms, z = samples()
    rows = []
    comparisons(d, z, rows)
    nonfatal(d, z, rows)
    forecasts(d, forms, z, rows)
    warning(d, forms, z, rows)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "cascadesound.csv", index=False, float_format="%.9g")
    print(frame.query("kind=='matched' or (scope=='all' and kind in ('brier','call'))").to_string(index=False))


if __name__ == "__main__":
    main()
