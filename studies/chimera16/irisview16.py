"""Iris. When a teammate is the only one firing, who can join them?

Development 5v5 preplant pauses. A fired in the last 32 ticks. All
other four teammates B were quiet in those ticks. Treat each candidate
as a possible second shooter. No filtering by later survival or contact.
Fixed primary: does anonymous gun activity improve held Brier for B
being the unique next additional friendly shooter, dealing opposing gun
damage, with both A and B surviving the next three seconds or through
round end if earlier? Direct comparison Full versus Step. Earlier death,
round end without qualifying damage and tied next shooters do not qualify.

Next selects a unique B with the earliest firearm shot among the four
new candidates in +1..192 ticks. Subsequent A shots do not count toward
the order. Join adds shooting before A dies. Hit requires Next plus B
dealing opposing gun HP on or after their shot and before A dies.
Success adds joint survival to Hit. Cover adds joint survival to Join.
Clean further limits Success to damage dealt before receiving gun HP.
Wait, Later and Waitcover respectively limit Join, Success and Cover
to a one-second lead to B's shot with neither incoming nor outgoing
opposing gun HP involving B and no death of A or B until then. These
are labels only. A can have further gun activity before B joins.

Link requires Success plus any shared damaged rival (A in -31..192,
B in +1..192), Answer requires Success plus B hitting any rival who
damaged A by gun in -31..0. Trade means B kills A's killer with a gun
strictly after A's opposing gun death. No Next requirement for Trade.
Danger is Next and B dies by the horizon. Loss is A or B dying. Hurt
is B receiving opposing gun HP. Lead requires Success and positive team
live count margin at three seconds. Ahead tests just the margin. Kill
requires Next and the opposing side losing the first life (any cause).
Miss means A dies before or on B's first shot, including B never firing.
Won is eventual round victory. No target identification enters advice.

Full assumes shared team telemetry and estimates of possible sight and
audibility. Screen flags from Laurel account for geometry, FOV, smoke and
flash at half-second intervals. Ready uses item class, ammunition, reload
and flash, without cooldown. Step includes public, equipment, sight,
movement, friendly activity and 125ms anonymous step bins from Marsh.
Full adds firearm activity within 2000 units estimated using interpolated
8Hz poses up through pause, suppressing any two-tick bin with an in-range
friendly shot. Aggregate over eight-tick bins. Gun drops steps. Coarse
suppresses overlapping eight-tick bins instead. Anygun includes friendly
shots. Peer substitutes another B's pulse counts, Team uses A and team
counts only, Old shifts all gun counts one second. Close uses 1100 units.
Order adds relative burst timing. Prior delays movement summaries by
half a second. Ray probes accessibility of points at 50 and 95 percent
of A's static aim ray up to 1800 units using the last 8Hz sample strictly
before the latest shot. It also measures turns and alignment toward those
points. No bullet simulation or smoke in this ray. Twist changes yaw by
90 degrees. Stale uses a pose half a second earlier. No hidden rival
state in predictors. Inputs do not imply hearing or coordination.

Strict refits hold out both teams, event and map. Teams allows shared
maps. Maps holds out maps only. Overlapping development checks. Ridge
penalty 25, logistic penalty 8 excluding intercept. Joint multiplies
logistic Next by logistic target probability fitted among training Next
cases. Scale Next scores down only where team sum exceeds one. Delay
factors out surviving a quiet first second, then trains on those rows.
Side forecasts pool means and maxima for direct ridge, sum individual
probabilities for Joint and Delay. Alerts select the earliest threshold
crossing per round across both sides, ties by score then row. Lead in
seconds to B's shot on hits. Long counts at least a second, clean also
checks waiting conditions. Groupcall includes correct B count on hits.
Choose compares top picks at every eligible clock including misses.

Contrast selects a pair with vs without a current gun pulse at the same
side-pause, closest by distance to A, HP and half-second displacement.
Matched requires identical readiness and sight status. Tight also limits
gaps to 300, 30 and 50 units respectively. Residual subtracts Step's
held difference. Context conditions on realized future events and is
descriptive only. Score and Side gains are Brier reductions, Choose gains
are capture differences, Calls, Groupcall and Context use observed minus
forecast. Series intervals hold fits fixed without multiplicity correction.

"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from elderberryview16 import wrap
from foxgloveview16 import matrix
from groveview16 import clock
from history16 import OUT, development
from laurelview16 import extract, sight
from rotateroute16 import bootstrap


def sample(d, h):
    raw, _ = extract(d, h)
    solo = ~raw["fired"][:, 1:, :32].any((1, 2))
    t = {k: v[solo] for k, v in raw.items()}
    team = t["team"]
    r = t["r"]
    n = len(r)
    e = np.arange(n).repeat(4)
    b = np.tile(np.arange(1, 5), n)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r[:, None], :, team]
    assert (pose[..., 5] > 0).all()
    assert (team[:, 0] == t["j"]).all()
    t.update(victory=d.win.to_numpy()[r] == (t["side"] == 0), pose=pose, e=e, b=b, slot=team[e, b], tick=clock(d)[r])
    return t


def history(d, t):
    r, team = t["r"], t["team"]
    t["rawpose"] = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    anchor = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        anchor[ix] = ix.min()
    log = np.load(OUT / "popfire-local.npz")["events"]
    assert (t["rawpose"][r, :, :, 5] > 0).all()
    lo, hi = np.searchsorted(log[:, 0], [anchor[r], anchor[r] + 1])
    # Rows contain only anonymous potential reports. Event identities
    # for follow-up contact are used exclusively to construct targets.
    bits = np.zeros((len(r), 5, 64), bool)
    close = np.zeros_like(bits)
    coarse = np.zeros_like(bits)
    unmasked = np.zeros_like(bits)
    touched = np.zeros((len(r), 5), bool)
    echo = np.zeros_like(touched)
    revenge = np.zeros_like(touched)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, hp = log[a:b].T
        dt = tick - t["tick"][k]
        own = (i >= 0) & (i // 5 == t["side"][k])
        other = (j >= 0) & (j // 5 != t["side"][k])
        shot = (dt <= 0) & (dt > -128) & (kind == 2) & (gun == 1) & (i >= 0)
        age = -dt[shot]
        src = i[shot]
        right = 16 - age // 8
        frac = (age % 8)[:, None, None] / 8
        xyz = t["rawpose"][r[k], right, :, :3] * (1 - frac) + t["rawpose"][r[k], right - 1, :, :3] * frac
        delta = xyz[:, team[k]] - xyz[np.arange(len(age)), src, None]
        dist = norm(delta)
        for threshold, array in [(2000, bits), (1100, close)]:
            rows, ear = np.where(dist <= threshold)
            flags = np.zeros((2, 5, 64), bool)
            flags[own[shot][rows].astype(int), ear, age[rows] // 2] = True
            array[k] = flags[0] & ~flags[1]
            if threshold == 2000:
                coarse[k] = flags[0] & ~flags[1].reshape(5, 16, 4).any(2).repeat(4, axis=1)
                unmasked[k] = flags.any(0)
        hit = own & other & (kind == 0) & (gun == 1) & (hp > 0)
        aft = hit & (dt >= 1) & (dt <= 192)
        fire = t["j"][k]
        shared = np.unique(j[hit & (i == fire) & (dt >= -31) & (dt <= 192)])
        attacker = np.unique(
            i[
                (i >= 0)
                & (i // 5 != t["side"][k])
                & (j == fire)
                & (dt >= -31)
                & (dt <= 0)
                & (kind == 0)
                & (gun == 1)
                & (hp > 0)
            ]
        )
        killers = np.unique(
            i[(i >= 0) & (i // 5 != t["side"][k]) & (j == fire) & (dt > 0) & (dt <= 192) & (kind == 1) & (gun == 1)]
        )
        touched[k] = np.isin(team[k], i[aft & np.isin(j, shared)])
        echo[k] = np.isin(team[k], i[aft & np.isin(j, attacker)])
        trade = (kind == 1) & (gun == 1) & own & np.isin(j, killers) & (dt > t["lost"][k, 0]) & (dt <= 192)
        revenge[k] = np.isin(team[k], i[trade])
    t.update(bits=bits, coarse=coarse, unmasked=unmasked, close=close, touched=touched, echo=echo, revenge=revenge)


def outcomes(t):
    e, b = t["e"], t["b"]
    times = t["shots"][:, 1:]
    lag = times.min(1)
    only = (times == lag[:, None]).sum(1) == 1
    shot = t["shots"][e, b]
    chosen = (shot <= 192) & (shot == lag[e]) & only[e]
    deal = t["deal"][e, b]
    hurt = t["hurt"][e, b]
    dead = t["lost"][e, b]
    fall = t["lost"][e, 0]
    alive = (dead > 192) & (fall > 192)
    win = (deal <= 192) & (deal >= shot) & chosen & alive
    good = chosen & (deal <= 192) & (deal >= shot) & (deal < fall)
    race = np.minimum.reduce([shot, dead, fall, hurt, deal])
    resp = chosen & (shot < fall)
    risk = chosen & (dead <= 192)
    waiting = (race >= 64) & (lag[e] >= 64)
    assert not (win & (race >= 64) & ~waiting).any()
    t.update(waiting=waiting, shot=shot, race=race, lead=deal, victim=fall, dead=dead, hurt_b=hurt)
    return dict(
        next=chosen,
        join=resp,
        hit=good,
        success=win,
        clean=win & (deal < hurt),
        later=win & (race >= 64),
        link=win & t["touched"][e, b],
        answer=win & t["echo"][e, b],
        trade=t["revenge"][e, b],
        danger=risk,
        loss=(dead <= 192) | (fall <= 192),
        hurt=(hurt <= 192),
        lead=win & (t["margin"][e, 0] > 0),
        ahead=t["margin"][e, 0] > 0,
        won=t["victory"][e],
        cover=resp & alive,
        wait=resp & (race >= 64),
        waitcover=resp & alive & (race >= 64),
        miss=(fall <= 192) & (shot >= fall),
        kill=chosen & ((t["first"][e] < t["down"][e]) & (t["first"][e] <= 192)),
    )


def line(d, t):
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene

    e, b = t["e"], t["b"]
    r = t["r"][e]
    p = t["pose"]
    # Immediately preceding 8Hz sample, no interpolation toward actual shot.
    moment = 15 - t["age"][e] // 8
    me = p[e, b, -1]
    out = np.zeros((len(e), 3, 8))
    for arena, idx in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ear = me[idx, :3].copy()
        ear[:, 2] += 60
        for k, (age, rotation) in enumerate(((0, 0), (4, 0), (0, 90))):
            a = p[e[idx], 0, moment[idx] - age]
            start = a[:, :3].copy()
            start[:, 2] += 60
            theta = np.deg2rad(a[:, 3] + rotation)
            phi = np.deg2rad(a[:, 4])
            unit = np.c_[np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), -np.sin(phi)]
            far = scene.run(
                np.ascontiguousarray(start, dtype=np.float32),
                np.ascontiguousarray(unit, dtype=np.float32),
                query="DISTANCE",
            )
            length = np.clip(far - 10, 10, 1800)
            focal = []
            for frac in [0.5, 0.95]:
                target = start + unit * (length * frac)[:, None]
                ok = clear(scene, ear, target)

                def center(pose, target=target):
                    delta = target - pose[:, :3] - [0, 0, 60]
                    yaw = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
                    return np.exp(-np.abs(wrap(pose[:, 3] - yaw)) / 22)

                aligned = center(me[idx])
                before = center(p[e[idx], b[idx], moment[idx]])
                focal.extend([ok, aligned * ok, (aligned - before) * ok, ok * np.exp(-norm(target - ear) / 700)])
            out[idx, k] = np.column_stack(focal)
        del mesh, scene
    assert np.isfinite(out).all()
    return out


def design(d, h, t):
    r, team, e, b = t["r"], t["team"], t["e"], t["b"]
    v, flash, pulses = sight(h, t)
    now = h[r[:, None], -1, team]
    old = h[r[:, None], -2, team]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], -1, team]
    armed = (gear[:, :, 0] >= 4) & (gear[:, :, 1] > 0) & (gear[:, :, 2] == 0) & ~flash
    a = t["pose"][e, 0]
    p = t["pose"][e, b]
    near = norm(p[:, -1, :3] - a[:, -1, :3])
    hp = now[:, :, 5]
    eq = now[:, :, 7]
    loss = old[:, :, 5] - hp
    face = v.any(-1)
    public = np.c_[
        np.ones(len(e)),
        t["side"][e],
        d.seconds.to_numpy()[r[e]] / 90,
        t["age"][e] / 32,
        t["fired"][e, 0, :32].sum(1) / 5,
        t["fired"][e, 0, 32:64].sum(1) / 5,
        hp[e].mean(1) / 100,
        eq[e].mean(1) / 5000,
        loss[e].sum(1) / 100,
        armed[e].sum(1),
    ]

    def person(i):
        q = t["pose"][e, i]
        return np.c_[
            hp[e, i] / 100,
            loss[e, i] / 100,
            eq[e, i] / 5000,
            gear[e, i, 0] == 4,
            armed[e, i],
            gear[e, i, 1].clip(0, 30) / 30,
            gear[e, i, 2],
            flash[e, i],
            now[e, i, 11],
            t["fired"][e, i, 32:64].any(1),
            norm(q[:, -1, :2] - q[:, -5, :2]) / 125,
            abs(wrap(q[:, -1, 3] - q[:, -5, 3])) / 60,
        ]

    def movement(q, other, offset):
        after = q[:, 16 - offset]
        mid = q[:, 14 - offset]
        before = q[:, 12 - offset]
        turn = abs(wrap(after[:, 3] - mid[:, 3]))
        delta = after[:, :2] - mid[:, :2]
        new = norm(delta)
        then = norm(mid[:, :2] - before[:, :2])
        theta = np.deg2rad(after[:, 3])
        return np.c_[
            new / 60,
            then / 60,
            (new < 15) & (then > 35),
            turn / 45,
            turn > 15,
            (delta[:, 0] * np.cos(theta) + delta[:, 1] * np.sin(theta)) / 60,
            (norm(before[:, :2] - other[:, 12 - offset, :2]) - norm(after[:, :2] - other[:, 16 - offset, :2])) / 100,
        ]

    def common(q, other):
        diff = other[:, -1, :2] - q[:, -1, :2]
        bearing = np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0]))
        return np.cos(np.deg2rad(wrap(bearing - q[:, -1, 3])))

    prox = np.exp(-near / 550)
    spacing = np.c_[
        near / 1500, prox, prox * armed[e, b], common(a, p), common(p, a), np.cos(np.deg2rad(a[:, -1, 3] - p[:, -1, 3]))
    ]
    eye = np.c_[
        face[e, b], face[e, 0], face[e, :, -1].sum(1), (v[e, b, -1] & v[e, 0, -1]).any(1), face[e, b, -1] * armed[e, b]
    ]

    def bins(z, shift=0):
        return z[:, :, shift : shift + 32].reshape(len(r), 5, 2, 4, 4).any(-1).sum(-1) / 4

    gun = bins(t["bits"])

    def activity(count):
        return np.c_[count, count > 0, count > 0.5]

    def grouped(z):
        return np.c_[activity(z[e, b]), z[e, 0], z[e].mean(1)]

    def pulse(f):
        bits = f[e, b, :16]
        first = 31 - t["fired"][e, 0, :32][:, ::-1].argmax(1)
        last = t["age"][e]
        # Only bins strictly before/after the burst boundaries.
        before = (bits & (2 * np.arange(16) > first[:, None])).any(1)
        after = (bits & (2 * np.arange(16) + 1 < last[:, None])).any(1)
        return np.c_[before, after, before & after, bits.sum(1) / 8]

    rays = line(d, t)
    peer = b % 4 + 1
    blocks = dict(
        state=np.c_[public, person(0), person(b), spacing],
        eye=eye,
        step=grouped(pulses[:, :, :2] / 4),
        gun=grouped(gun),
        team=np.c_[gun[e, 0], gun[e].mean(1)],
        peer=np.c_[activity(gun[e, peer]), gun[e, 0], gun[e].mean(1)],
        old=grouped(bins(t["bits"], 32)),
        short=grouped(bins(t["close"])),
        coarse=grouped(bins(t["coarse"])),
        anygun=grouped(bins(t["unmasked"])),
        order=pulse(t["bits"]),
        move=np.c_[movement(a, p, 0), movement(p, a, 0)],
        prior=np.c_[movement(a, p, 4), movement(p, a, 4)],
        ray=rays[:, 0],
        stale=rays[:, 1],
        twist=rays[:, 2],
    )
    stable = "state eye move"
    full = stable + " step gun"
    specs = dict(
        coarse=stable + " step coarse",
        anygun=stable + " step anygun",
        base=stable,
        step=stable + " step",
        gun=stable + " gun",
        full=full,
        peer=stable + " step peer",
        old=stable + " step old",
        close=stable + " step short",
        team=stable + " step team",
        order=full + " order",
        prior="state eye prior step gun",
        noeye="state move step gun",
        ray=full + " ray",
        stale=full + " stale",
        twist=full + " twist",
    )
    t.update(
        gun=gun[e, b, 0] > 0,
        previous=gun[e, b, 1] > 0,
        step=pulses[e, b, 0] > 0,
        seen=face[e, b, -1],
        armed=armed[e, b],
        near=near,
        speed=norm(p[:, -1, :2] - p[:, -5, :2]),
        hp=hp[e, b],
        stable=loss[e, b] == 0,
    )
    return matrix(blocks, specs)


def staged(d, r, x, specs, y, pred, t):
    from exactbridge16 import partners
    from gentianview16 import logistic

    methods = {"next": None, "join": "next", "success": "next", "cover": "next", "later": "next", "wait": "next"}
    for name in ("full", "step", "ray"):
        forms = x[:, specs[name]]
        delayed = {k: np.zeros(len(r)) for k in ("wait", "later")} if name == "ray" else {}
        out = {k: np.zeros(len(r)) for k in methods}
        conditional = {k: np.zeros(len(r)) for k in methods if k != "next"}
        for tr, te in partners(d, r, 0, "both", True):
            a = forms[tr]
            b = forms[te]
            if delayed:
                clean = t["waiting"][tr]
                survival = logistic(a, clean.astype(float), b)
                for key, v in delayed.items():
                    v[te] = survival * logistic(a[clean], y[key][tr][clean].astype(float), b)
            sel = y["next"][tr]
            for key, req in methods.items():
                if key in ("success", "next", "join"):
                    out[key][te] = logistic(a, y[key][tr].astype(float), b)
                if req:
                    conditional[key][te] = logistic(a[sel], y[key][tr][sel].astype(float), b)
        if delayed:
            for v in delayed.values():
                v /= np.maximum(1, v.reshape(-1, 4).sum(1)).repeat(4)
            pred["delay"] = delayed
        # At most one new first shooter. Normalize only excess team mass.
        raw = out["next"]
        chosen = raw / np.maximum(1, raw.reshape(-1, 4).sum(1)).repeat(4)
        assert (chosen.reshape(-1, 4).sum(1) <= 1.00001).all()
        pred["log_" + name] = {k: out[k] for k in ("success", "next", "join")}
        pred["joint_" + name] = {k: (v * chosen) for k, v in conditional.items()}
        pred["joint_" + name]["next"] = chosen


def stats(d, t, r, y, pred, split, rows):
    strict = split == "strict"
    groups = {"all": np.ones(len(r), bool)}
    if strict:
        groups.update(
            blind=~t["seen"],
            ready=t["armed"] & ~t["seen"] & t["stable"],
            report=t["gun"],
            fresh=t["gun"] & ~t["previous"],
        )
    for scope, mask in groups.items():
        checks = [("full", "step"), ("full", "peer"), ("full", "old"), ("ray", "full")]
        if scope == "all" and strict:
            checks.extend(
                [
                    ("delay", "joint_ray"),
                    ("delay", "ray"),
                    ("full", "gun"),
                    ("full", "coarse"),
                    ("full", "anygun"),
                    ("full", "team"),
                    ("full", "close"),
                    ("full", "prior"),
                    ("full", "noeye"),
                    ("ray", "twist"),
                    ("ray", "stale"),
                    ("order", "full"),
                    ("log_full", "log_step"),
                    ("joint_full", "joint_step"),
                    ("joint_full", "log_full"),
                    ("joint_ray", "joint_full"),
                    ("joint_full", "full"),
                ]
            )
        boot = bootstrap(d, r[mask])
        for name, ref in checks:
            for key in list(y) if scope == "all" and strict else ["success", "join", "next", "cover", "later"]:
                if key not in pred[name] or key not in pred[ref]:
                    continue
                truth = y[key][mask]
                q = pred[name][key][mask]
                alt = pred[ref][key][mask]
                loss = (truth - q) ** 2
                base = (truth - alt) ** 2
                rows.append(
                    dict(
                        test="score",
                        split=split,
                        scope=scope,
                        target=key,
                        model=name,
                        ref=ref,
                        n=len(q),
                        hits=truth.sum(),
                        rate=truth.mean(),
                        pred=q.mean(),
                        brier=loss.mean(),
                        base=base.mean(),
                        **boot(base - loss),
                    )
                )


def matched(d, t, y, pred, rows):
    idx = np.arange(len(t["e"])).reshape(-1, 4)
    a, b = idx[:, :, None], idx[:, None, :]

    def dist(key):
        return abs(t[key][a] - t[key][b])

    def same(key):
        return t[key][a] == t[key][b]

    cue = t["gun"][a] & ~t["gun"][b]
    ready = cue & same("armed") & same("seen")
    near = ready & (dist("near") <= 300) & (dist("speed") <= 50) & (dist("hp") <= 30)
    price = dist("near") / 300 + dist("speed") / 50 + dist("hp") / 30
    for scope, elig in dict(mixed=cue, matched=ready, tight=near).items():
        ids = np.flatnonzero(elig.any((1, 2)))
        q = np.where(elig, price, np.inf)[ids].reshape(len(ids), 16).argmin(1)
        first = idx[ids, q // 4]
        other = idx[ids, q % 4]
        boot = bootstrap(d, t["r"][ids])
        for key in ["success", "next", "join", "cover", "hurt", "danger", "later"]:
            truth = y[key].astype(float)
            diff = truth[first] - truth[other]
            gap = pred["step"][key][first] - pred["step"][key][other]
            for model, z in [("raw", diff), ("residual", diff - gap)]:
                rows.append(
                    dict(
                        test="contrast",
                        scope=scope,
                        split="strict",
                        target=key,
                        model=model,
                        n=len(ids),
                        hits=truth[first].sum(),
                        other=truth[other].sum(),
                        rate=truth[first].mean(),
                        pred=truth[other].mean(),
                        base=gap.mean(),
                        **boot(z),
                    )
                )


def alerts(d, t, r, y, pred, rows):
    seq = t["seq"][t["e"]]
    tick = t["tick"][t["e"]]
    for key, cuts in dict(
        success=[0.075, 0.15, 0.25],
        next=[0.25, 0.4, 0.6],
        join=[0.25, 0.4],
        cover=[0.15, 0.3],
        later=[0.05, 0.1],
        wait=[0.075, 0.15, 0.25],
    ).items():
        for name in ["full", "step", "joint_full", "joint_step", "joint_ray", "delay"]:
            if key not in pred[name]:
                continue
            score = pred[name][key]
            for cut in cuts:
                ids = first(seq, tick, score, score >= cut)
                if len(ids) < 12:
                    continue
                truth = y[key][ids]
                hit = ids[truth]
                lag = t["shot"][hit]
                delay = t["lead"][hit]
                rows.append(
                    dict(
                        test="calls",
                        scope="all",
                        split="strict",
                        model=name,
                        target=key,
                        cut=cut,
                        n=len(ids),
                        hits=len(hit),
                        rate=truth.mean(),
                        pred=score[ids].mean(),
                        rounds=len(np.unique(seq)),
                        possible=len(np.unique(seq[y[key]])),
                        lead=np.median(lag) / 64 if len(hit) else np.nan,
                        long=(lag >= 64).sum(),
                        clean=(t["race"][hit] >= 64).sum(),
                        damage_delay=np.median(delay) / 64 if len(hit) and key in ("success", "later") else np.nan,
                        **{
                            k: y[k][ids].sum()
                            for k in ["next", "join", "hit", "success", "link", "danger", "loss", "won"]
                        },
                        **bootstrap(d, r[ids])(truth - score[ids]),
                    )
                )
                if key == "join" and name == "joint_full" and cut == 0.25:
                    for condition in [y["later"][ids], y["link"][ids], y["danger"][ids], ~truth]:
                        cand = ids[condition & t["gun"][ids] & ~t["seen"][ids]]
                        if len(cand):
                            j = cand[score[cand].argmax()]
                            print(
                                "row A B ready shot HP self-death A-death success link p",
                                r[j],
                                t["j"][t["e"][j]],
                                t["slot"][j],
                                t["armed"][j],
                                t["shot"][j],
                                t["lead"][j],
                                t["dead"][j],
                                t["victim"][j],
                                y["success"][j],
                                y["link"][j],
                                round(score[j], 4),
                            )
    # Same clock, forecast-selected B versus distance and competing models.
    idx = np.arange(len(r)).reshape(-1, 4)
    for key in ("next", "join", "success", "cover"):

        def top(score):
            return idx[np.arange(len(idx)), score[idx].argmax(1)]

        for scope, mask in [("all", np.ones(len(idx), bool)), ("mixed", t["gun"][idx].any(1) & ~t["gun"][idx].all(1))]:
            boot = bootstrap(d, t["r"][mask])
            for name in ["full", "joint_full", "joint_ray"]:
                pick = top(pred[name][key])[mask]
                for ref, score in [
                    ("near", -t["near"]),
                    ("step", pred["step"][key]),
                    ("joint_step", pred["joint_step"][key]),
                    ("peer", pred["peer"][key]),
                ]:
                    alt = top(score)[mask]
                    hit = y[key][pick]
                    other = y[key][alt]
                    rows.append(
                        dict(
                            test="choose",
                            scope=scope,
                            split="strict",
                            model=name,
                            target=key,
                            ref=ref,
                            n=len(pick),
                            hits=hit.sum(),
                            other=other.sum(),
                            rate=hit.mean(),
                            pred=other.mean(),
                            possible=y[key][idx[mask]].sum(),
                            **boot(hit.astype(float) - other),
                        )
                    )


def collective(d, t, x, specs, y, pred, rows):
    """Direct side-level forecasts or summed nested player forecasts."""
    r = t["r"]
    idx = np.arange(len(t["e"])).reshape(-1, 4)
    keys = ["next", "join", "success", "later", "wait", "cover"]
    side = {k: y[k][idx].any(1) for k in keys}
    for k in keys:
        assert side[k].sum() == y[k].sum()
    mean = x[idx].mean(1)
    mx = x[idx].max(1)
    cols = {k: np.r_[specs[k], specs[k][1:] + x.shape[1]] for k in ("step", "full", "ray")}
    _, scores = next(forecast(d, t, np.c_[mean, mx], cols, side))
    for name in ("joint_step", "joint_full", "joint_ray"):
        scores[name] = {k: pred[name][k][idx].sum(1) for k in keys}
    stats = bootstrap(d, r)
    for key in keys:
        truth = side[key]
        for name, ref in [
            ("joint_full", "full"),
            ("joint_ray", "ray"),
            ("joint_full", "joint_step"),
            ("joint_ray", "joint_full"),
            ("full", "step"),
            ("ray", "full"),
        ]:
            a = scores[name][key]
            b = scores[ref][key]
            loss = (truth - a) ** 2
            base = (truth - b) ** 2
            rows.append(
                dict(
                    test="side",
                    scope="all",
                    split="strict",
                    model=name,
                    target=key,
                    ref=ref,
                    n=len(r),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=a.mean(),
                    brier=loss.mean(),
                    base=base.mean(),
                    **stats(base - loss),
                )
            )
        if key not in ("join", "wait", "success"):
            continue
        if key == "wait":
            scores["delay"] = {"wait": pred["delay"]["wait"][idx].sum(1)}
        for name in (
            ("joint_ray", "ray", "joint_step", "delay") if key == "wait" else ("joint_ray", "ray", "joint_step")
        ):
            a = scores[name][key]
            for cut in {"join": [0.35, 0.5, 0.65], "wait": [0.15, 0.25], "success": [0.15, 0.25]}[key]:
                ids = first(t["seq"], t["tick"], a, a >= cut)
                if len(ids) < 15:
                    continue
                has = truth[ids]
                actual = idx[ids][y[key][idx[ids]]]
                chosen = idx[ids, pred[name][key][idx[ids]].argmax(1)]
                correct = y[key][chosen]
                lag = t["shot"][actual]
                rows.append(
                    dict(
                        test="groupcall",
                        scope="all",
                        split="strict",
                        model=name,
                        target=key,
                        cut=cut,
                        n=len(ids),
                        hits=has.sum(),
                        rate=has.mean(),
                        pred=a[ids].mean(),
                        rounds=len(np.unique(t["seq"])),
                        possible=len(np.unique(t["seq"][truth])),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        long=(lag >= 64).sum(),
                        correct=correct.sum(),
                        named_long=(correct & (t["shot"][chosen] >= 64)).sum(),
                        success=side["success"][ids].sum(),
                        **bootstrap(d, r[ids])(has - a[ids]),
                    )
                )
                if key == "join" and name == "joint_ray" and cut == 0.5:
                    for kind in (has & correct & (t["shot"][chosen] >= 64), has & ~correct, ~has):
                        candidates = np.flatnonzero(kind)
                        if len(candidates):
                            pick = candidates[a[ids[candidates]].argmax()]
                            who = idx[ids[pick]][y[key][idx[ids[pick]]]]
                            print(
                                "side case row p A B actual_B lag",
                                r[ids[pick]],
                                round(a[ids[pick]], 4),
                                t["j"][ids[pick]],
                                t["slot"][chosen[pick]],
                                t["slot"][who],
                                t["shot"][who],
                            )
    # Signed outcomes are retrospective. Compare observed classifications
    # with a pre-pause benchmark averaged across the four candidates.
    actual = idx[np.arange(len(r)), y["next"][idx].argmax(1)]
    for scope, mask in dict(
        join=side["join"],
        success=side["success"],
        danger=y["danger"][actual],
        later=side["later"],
        no_next=~side["next"],
        clean=y["clean"][actual],
    ).items():
        for key in ["ahead", "won"]:
            truth = y[key][actual][mask]
            base = pred["full"][key][idx].mean(1)[mask]
            rows.append(
                dict(
                    test="context",
                    scope=scope,
                    split="strict",
                    target=key,
                    model="full",
                    n=len(truth),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=base.mean(),
                    **bootstrap(d, r[mask])(truth - base),
                )
            )


def main():
    d, h = development()[:2]
    t = sample(d, h)
    history(d, t)
    y = outcomes(t)
    x, specs = design(d, h, t)
    r = t["r"][t["e"]]
    print(len(r), {k: int(v.sum()) for k, v in y.items()}, flush=True)
    rows = []
    for split, pred in forecast(d, dict(r=r), x, specs, y):
        if split == "strict":
            staged(d, r, x, specs, y, pred, t)
            matched(d, t, y, pred, rows)
            alerts(d, t, r, y, pred, rows)
            collective(d, t, x, specs, y, pred, rows)
        stats(d, t, r, y, pred, split, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "irisview.csv", index=False, float_format="%.8f")
    print(
        table.query("test=='score' and scope=='all' and split=='strict' and model=='full' and ref=='step'")[
            ["target", "hits", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        table.query("test=='calls' and model=='joint_full'")[
            ["target", "n", "cut", "hits", "rate", "pred", "lead", "long", "success", "link", "danger"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
