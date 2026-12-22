"""Feldspar. Can an injured player's response localize the threat for cover?

Strict development spectator study. At fresh opposing preplant gun HP
(no gun damage to that victim in the preceding second), require a live
shooter, victim and another friendly at impact. At 0, 16 or 32 ticks,
keep the round if still underway with no deaths since impact, including
the impact itself. The source remains anonymous for prediction. Use
only friendly poses, gear, prior fire, HP taken and public roster counts.
No enemy pose, sight flags, HP, damage credit or identity enters a forecast.
Opportunity selection, supervised training and evaluation use the demo.
No direct estimate of perceived cues, communication or deliberate help.

Primary locked before scoring. At +16 identify which OTHER teammate
first deals gun HP to that attacker over the following two seconds.
Count ties, no damage and earlier round endings without a reply as
null. Retain previous engagements. Compare Infer to Direct on strict
summed Brier of the five possible slots plus null. Fit on matching
clocks. Test transfer to map, team and event exclusions. Also score
helper kills the attacker (finish), that kill after attacker kills
victim (trade), helper survives after trade (safe), original victim
survives with helper finishing (rescue), helper survives after any
damage (survive), first shot >=32 ticks later through the hit with no
discharge over the previous 32 ticks (fresh), and delayed hit >=64
ticks later. For all, require the named first helper. Round win uses
the victim side. All outcomes stop at round end, with fixed elapsed
windows except the round result.

Infer learns to reconstruct the position at the original wound in 40
bearing-range cells from the wounded player's posture and fire. This
is a distribution, never a proposed exact position. Use those cells in
training to condition the anticipated reply on potential lines from
each teammate to the shared target. At test, integrate linear responses
over the cross-fitted location probabilities BEFORE clipping each rate
and normalizing within-team helper shares. Training on true sectors avoids
stacking in-sample predictions. The decision reads no labels from its
held demos. All reported controls use the same eligibility. Series and
rounds can contribute many overlapping episodes. Bootstrap intervals
resample whole series with predictions fixed.

The attacker's impact location is a training and evaluation label only.
Bin yaw relative to the victim at that instant by nearest circular
center, and 3D distance by nearest range. Probe each center at victim
eye height with static wall rays, ignoring smoke, slope and stance at
the target. Update (Infer) multiplies separately normalized ridge
bearing and range estimates. Joint instead directly predicts 40 cells.
Before uses just impact-time victim information in this reconstruction.
Reverse mirrors the relative direction probabilities. Focus and Aimed
use fixed angular weights. Direct already observes the same summaries
weighted by Focus and Aimed, with current resources, firing activity,
movement and posture. Allies gives localization additional helper aim
and discharge cues. Peer cycles assigned shares through eligible helpers.
Assign keeps Direct helper shares and Chance keeps Direct event rates.
Mix averages both rate and allocation separately. All share a single
allocation among training responders. Fresh transfers active helper
mass to null. Initial poses use only samples through forecast time.

Exploratory changes to localization only. Frozen retains the victim's
initial aim while updating the remaining inputs. Prior_turn substitutes
pre-injury angular changes over 16 ticks. Mute drops new victim fire
counts and recency. Angle_only adds just the later aim. Tracking means
at least 10 degrees of yaw change from impact. Quiet requires no helper
firearm discharge in the 32 ticks through the forecast. Full is 5v5.
Positive gain means lower loss, origin scores sum over the specified
task bins. Calls at each threshold select the first qualifying clock
per round, with highest score breaking ties. Lead is median seconds
to damage on correct names, and Second counts hits with at least one
second. Examples are illustrative selections with large revisions.
Their tick and offsets are relative to injury, with 64 ticks/second.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from epidotecue16 import angle, calls, dist, eye, named, norm
from exactbridge16 import partners
from history16 import OUT, development
from peonycue16 import slot
from sight16 import TriangleMesh, clear, rtcore_scene
from teakcue16 import stats
from varisciteview16 import ridge

DIRECTIONS = np.array([-180, -90, -45, -20, -7, 0, 7, 20, 45, 90])
RANGES = np.array([220, 550, 1000, 1650])
BEARING = np.repeat(DIRECTIONS, 4)
REACH = np.tile(RANGES, 10)
TIMES = np.array([-32, -16, 0, 16, 32])


def dataset():
    with np.load(OUT / "refugegrid-local.npz") as f:
        idx = np.searchsorted(f["off"], TIMES)
        np.testing.assert_array_equal(f["off"][idx], TIMES)
        x = f["x"][:, idx]
        d = {k: f[k] for k in ("r", "tick", "i", "j", "start", "remaining")}
    return development()[0], d, x, np.load(OUT / "popfire-local.npz")["events"]


def build(data, age):
    d, c, poses, raw = data
    r, t, k, v = [c[name] for name in ("r", "tick", "i", "j")]
    left = c["remaining"]
    clock = (t - c["start"]) / 64
    at = np.searchsorted(TIMES, age)
    side = v // 5
    n = len(r)
    index = np.arange(n)
    l, f = np.searchsorted(raw[:, 0], [r, r + 1])
    count = f - l
    u = np.repeat(index, count)
    q = np.arange(len(u)) + (l - count.cumsum() + count)[u]
    dt = raw[q, 1] - t[u]
    m = (dt > -64) & (dt <= age + 128)
    dt, u = dt[m], u[m]
    i, j, gun, kind, amt = raw[q[m], 2:].T
    dead = (j >= 0) & (kind == 1)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    received = (kind == 0) & (j >= 0) & (amt > 0)
    hit = received & (gun == 1) & (i >= 0) & (j == k[u]) & (i // 5 == side[u]) & (i != v[u])
    frag = dead & (gun == 1) & (i >= 0) & (j == k[u]) & (i // 5 == side[u]) & (i != v[u])

    def first(mask, who, after):
        dst = np.full((n, 10), 999)
        a = mask & (dt > after)
        np.minimum.at(dst, (u[a], who[a]), dt[a])
        return dst

    death = first(dead, j, -1)
    dealt = first(hit, i, age)
    alltrade = first(frag, i, age)
    shot = first(fire, i, age)
    live = poses[:, 2, :, 5] > 0
    ally = np.arange(10) // 5 == side[:, None]
    mates = live & ally & (np.arange(10) != v[:, None])
    valid = (left > age) & live[index, k] & live[index, v] & mates.any(1) & (death.min(1) > age)
    act, person = np.where(mates & valid[:, None])
    good = np.where(valid)[0]
    size = mates.sum(1)[good]
    g = np.repeat(np.arange(len(good)), size)
    assert np.array_equal(good[g], act)
    begin = size.cumsum() - size
    wrong = begin[g] + (np.arange(len(g)) - begin[g] + 1) % size[g]
    track = poses[act, : at + 1, person].copy()
    for m in range(1, len(track[0])):
        missing = track[:, m, 5] <= 0
        track[missing, m] = track[missing, m - 1]
    injured = poses[good, : at + 1, v[good]].copy()
    for m in range(1, len(injured[0])):
        missing = injured[:, m, 5] <= 0
        injured[missing, m] = injured[missing, m - 1]
    anchor = injured[:, 2]
    dx = poses[good, 2, k[good], :3] - anchor[:, :3]
    label = 4 * dist((angle(dx) - anchor[:, 3])[:, None], DIRECTIONS).argmin(1) + np.abs(
        norm(dx)[:, None] - RANGES
    ).argmin(1)
    wound = good, v[good]
    victim_dead = first(dead & (i == k[u]), j, -1)[wound]
    loc = dealt.argmin(1)
    order = np.sort(dealt, axis=1)
    reply = order[good, 0] < order[good, 1]
    answer = loc[good]
    got = good, answer
    assert mates[got][reply].all()
    safe = death[got] == 999
    finish = alltrade[got] < 999
    trade = finish & (victim_dead < alltrade[got])

    def history(end):
        lag = end - dt
        out = np.zeros((n, 10, 7))
        for h, (a, b) in enumerate(((fire, i), ((kind == 3) & (i >= 0), i), (received, j))):
            for s in (0, 1):
                m = a & (lag >= 16 * s) & (lag < 16 * (s + 1))
                np.add.at(out[:, :, h * 2 + s], (u[m], b[m]), 1)
                if h == 0:
                    np.maximum.at(out[:, :, 6], (u[m], b[m]), 1 - lag[m] / 32)
        return out

    now, old = history(age), history(0)
    quiet = now[got][:, 6] == 0
    lead = shot[got] - age
    fresh = quiet & (lead >= 32) & (shot[got] <= dealt[got])
    targets = dict(
        reply=reply,
        trade=reply & trade,
        safe=reply & trade & safe,
        fresh=reply & fresh,
        survive=reply & safe,
        delayed=reply & (dealt[got] >= age + 64),
        finish=reply & finish,
        rescue=reply & finish & (death[wound] == 999),
    )
    assert ((death[got] == 999) | (death[got] > age)).all()
    frame = d.iloc[r[good]].reset_index(drop=True)
    win = frame.win.to_numpy(bool) == (side[good] == 0)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r[good]]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = frame["map"].to_numpy()[ix]
    folds = dict(
        strict=list(partners(d, r[good[ix]], 0, "both", True)),
        teams=list(partners(d, r[good[ix]], 0, "both", False)),
        maps=[(arena != a, arena == a) for a in np.unique(arena)],
    )
    for folds_k in folds.values():
        assert (np.stack([b for a, b in folds_k]).sum(0) == 1).all()
    current = now[act, person]
    assert not (person == v[act]).any() and (track[:, -1, 5] > 0).all()
    print("landmark", age, len(good), len(g), {k: int(v.sum()) for k, v in targets.items()}, flush=True)
    return dict(
        frame=frame,
        age=age,
        folds=folds,
        group=group,
        g=g,
        person=person,
        begin=begin,
        size=size,
        wrong=wrong,
        r=r[good],
        tick=t[good],
        k=k[good],
        v=v[good],
        side=side[good],
        anchor=anchor,
        track=track,
        clock=clock[good],
        other=(live & ~ally).sum(1)[good],
        now=current,
        old=old[act, person],
        victim=old[wound],
        vnow=now[wound],
        injured=injured,
        label=label,
        lost=victim_dead,
        targets=targets,
        answer=answer,
        win=win,
        shot=lead,
        lag=dealt[got] - age,
        kill=alltrade[got] - age,
        chosen=(person == answer[g]) & reply[g],
    )


def geometry(t):
    # Role hypotheses depend on the wound pose, without any shooter data.
    a = t["anchor"]
    origin = eye(a)
    n = len(a)
    yaw = np.deg2rad(a[:, 3, None] + BEARING)
    shift = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=-1)
    targets = (origin[:, None] + shift * REACH[None, :, None]).astype("f")
    g = t["g"]
    helper = eye(t["track"][:, -1])
    access = np.zeros((len(helper), len(BEARING)), bool)
    prior = np.zeros((n, len(BEARING)), bool)
    maps = t["frame"]["map"].to_numpy()
    for arena in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q = np.flatnonzero(maps == arena)
        prior[q] = clear(scene, np.repeat(origin[q], len(BEARING), axis=0), targets[q].reshape(-1, 3)).reshape(
            len(q), -1
        )
        w = np.flatnonzero(maps[g] == arena)
        access[w] = clear(scene, np.repeat(helper[w], len(BEARING), axis=0), targets[g[w]].reshape(-1, 3)).reshape(
            len(w), -1
        )
        del mesh, scene, tri
    return targets, prior, access


def body(a, prior, c):
    drift = eye(a) - eye(prior)
    turn = np.deg2rad(a[:, 3] - prior[:, 3])
    return np.c_[
        a[:, 5] / 100,
        a[:, 6] / 100,
        a[:, 7] / 4000,
        a[:, 8] > 0,
        a[:, 9:12],
        a[:, 14].clip(max=1),
        a[:, 4] / 45,
        c,
        np.sin(turn),
        np.cos(turn),
        dist(a[:, 3], prior[:, 3]) / 60,
        norm(drift) / 64,
        np.abs(a[:, 4] - prior[:, 4]) / 20,
    ]


def inputs(t):
    n = t["size"]
    g = t["g"]
    start = t["begin"]
    x = t["track"][:, -1]
    old = t["track"][:, -2]
    a = t["anchor"]
    b = t["injured"][:, -1]
    pre = t["injured"][:, 1]
    role = body(x, old, t["now"])
    delta = eye(b[g]) - eye(x)
    sep = norm(delta)
    near = np.exp(-sep / 600)
    look = np.exp(-dist(angle(delta), x[:, 3]) / 35)
    parallel = np.cos(np.deg2rad(x[:, 3] - b[g, 3]))
    closing = (norm(eye(b[g]) - eye(old)) - sep) / 64
    simple = np.c_[
        role,
        near,
        np.exp(-sep / 200),
        np.log1p(sep) / 8,
        np.abs(delta[:, 2]) / 256,
        look,
        near * look,
        parallel,
        near * parallel,
        near * t["now"][:, 6],
        closing,
        near * closing,
    ]
    baseline = np.c_[
        np.ones(len(n)),
        n,
        t["other"],
        t["side"],
        n == 1,
        t["other"] == 1,
        n + 1 == t["other"],
        np.sign(n + 1 - t["other"]),
        t["clock"] / 100,
        body(a, pre, t["victim"]),
    ]
    response = np.c_[baseline, body(b, a, t["vnow"])] if t["age"] else baseline
    points, prior, access = geometry(t)
    dv = points - eye(b)[:, None]
    diff = points[g] - eye(x)[:, None]
    angles = dist(angle(diff), x[:, 3, None])
    verror = dist(angle(dv), b[:, 3, None])
    v = np.exp(-verror / 14)
    face = np.exp(-angles / 18)
    range_score = np.exp(-norm(diff) / 800)
    cover = access * face
    joint = prior[g] * cover
    history = dist(angle(points[g] - eye(old)[:, None]), old[:, 3, None])
    gain = face - np.exp(-history / 18)
    fire = t["now"][:, 6, None]
    vfire = t["vnow"][:, 6, None]
    # Bounded fractional terms, no forbidden opponent or label input.
    hidden = np.stack(
        (
            face,
            range_score,
            access,
            cover,
            joint,
            cover * range_score,
            cover * fire,
            cover * v[g],
            gain,
            gain * access,
            cover * near[:, None],
            (angles <= 8) & access,
        ),
        axis=-1,
    )
    pool = np.maximum.reduceat(hidden, start, axis=0)
    profile = np.concatenate((pool, np.stack([prior, v, v * vfire, v * prior], axis=-1)), axis=-1)
    # Same features in the fixed-focus direct comparison. Emphasize the
    # original victim axis, then the victim current aim over clear points.
    focus = np.exp(-np.abs(BEARING) / 10)[None, :] * (0.2 + 0.8 * prior)
    focus /= focus.sum(1, keepdims=True)
    aimed = (0.05 + v) * (0.2 + 0.8 * prior)
    aimed /= aimed.sum(1, keepdims=True)

    def avg(m, w):
        return np.einsum("nk,nkd->nd", w, m)

    direct = np.c_[simple, avg(hidden, focus[g]), avg(hidden, aimed[g])]
    team = np.c_[
        response, np.maximum.reduceat(direct, start, axis=0), np.add.reduceat(simple, start, axis=0) / n[:, None]
    ]
    # Bearing-relative origin learner plus sensitivity to exact timing.
    before = np.c_[baseline, prior.astype(float)]
    update = np.c_[response, prior, v.reshape(-1, 10, 4).mean(2), (v * vfire).reshape(-1, 10, 4).max(2)]
    extra = {}
    if t["age"]:
        # Only modify what the localization model sees. Direct and
        # conditional response models remain unchanged.
        for key in ("frozen", "prior_turn", "mute", "angle_only"):
            pose = b.copy()
            shots = t["vnow"].copy()
            if key == "frozen":
                pose[:, 3:5] = a[:, 3:5]
            elif key == "prior_turn":
                pose[:, 3:5] = 2 * a[:, 3:5] - pre[:, 3:5]
            elif key == "mute":
                shots[:, :2] = 0
                shots[:, 6] = 0
            else:
                pose = a.copy()
                pose[:, 3:5] = b[:, 3:5]
                shots = t["victim"].copy()
            phi = angle(points - eye(pose)[:, None])
            probe = np.exp(-dist(phi, pose[:, 3, None]) / 14).reshape(-1, 10, 4)
            extra[key] = np.c_[baseline, body(pose, a, shots), prior, probe.mean(2), probe.max(2) * shots[:, 6, None]]
    allies = np.c_[update, pool[:, :, 6].reshape(-1, 10, 4).mean(2), pool[:, :, 3].reshape(-1, 10, 4).mean(2)]
    return dict(
        extra=extra,
        before=before,
        update=update,
        allies=allies,
        focus=focus,
        aimed=aimed,
        direct=direct,
        team=team,
        hidden=hidden,
        profile=profile,
    )


def posterior(t, f):
    y = np.eye(40)[t["label"]]
    n = len(y)
    folds = t["folds"]
    truth = y.reshape(-1, 10, 4)
    target = np.c_[truth.sum(2), truth.sum(1), y]
    known = np.ones(n, bool)

    def positive(p):
        p = p.clip(0.001, 1)
        return p / p.sum(1)[:, None]

    z = {s: dict(focus=f["focus"], aimed=f["aimed"], uniform=np.ones_like(y) / 40) for s in folds}
    for name in ("before", "update", "allies", *f["extra"]):
        cols = f[name] if name in f else f["extra"][name]
        pred = ridge(cols, target, known, t["group"], folds, 65, True)
        for s, q in pred.items():
            bear = positive(q[:, :10])
            reach = positive(q[:, 10:14])
            z[s][name] = (bear[:, :, None] * reach[:, None, :]).reshape(-1, 40)
            if name == "update":
                z[s]["joint"] = positive(q[:, 14:])
                z[s]["reverse"] = (bear[:, (-np.arange(10)) % 10, None] * reach[:, None, :]).reshape(-1, 40)
    return z


def given(x, h, label, y, fit, group, folds, penalty, intercept):
    # Exact per-demo sufficient statistics. Use true locations only in
    # training sums. Held prediction evaluates every possible sector.
    n = len(x)
    ids = np.arange(n)
    d = x.shape[1]
    xh = np.c_[x, h[ids, label]]
    reg = np.eye(xh.shape[1]) * penalty
    if intercept:
        reg[0, 0] = 0
    order = ids[fit]
    order = order[np.argsort(group[order], kind="stable")]
    blocks = np.split(order, np.searchsorted(group[order], np.arange(1, group.max() + 1)))
    xx = np.stack([xh[q].T @ xh[q] for q in blocks])
    xy = np.stack([xh[q].T @ y[q] for q in blocks])
    out = {}
    for split, pairs in folds.items():
        est = np.zeros((len(x), h.shape[1], y.shape[1]), np.float32)
        for train, test in pairs:
            w = np.linalg.solve(xx[train].sum(0) + reg, xy[train].sum(0))
            take = test[group]
            est[take] = (x[take] @ w[:d])[:, None] + h[take] @ w[d:]
        out[split] = est
    return out


def clean(r):
    b = r.clip(1e-7, 1)
    b[:, 1:-1] = np.minimum(b[:, 1:-1], b[:, :1])
    b[:, 1] = np.minimum(b[:, 1], b[:, 6])
    b[:, 2] = np.minimum(b[:, 2], np.minimum(b[:, 1], b[:, 4]))
    b[:, 7] = np.minimum(b[:, 7], b[:, 6])
    return b


def predict(t, f, p):
    n = t["size"]
    start = t["begin"]
    g = t["g"]
    ids = t["group"]
    folds = t["folds"]
    y = np.column_stack([*t["targets"].values(), t["win"]]).astype(float)
    fit = t["targets"]["reply"][g]
    base = 1 / n[g]
    position = (t["chosen"] - base)[:, None]

    def center(x):
        mu = np.add.reduceat(x, start, axis=0)
        return x - mu[g] / n[g].reshape(-1, *([1] * (x.ndim - 1)))

    def shrink(a):
        val = (base + a).clip(0.005, 1)
        fractions = val / np.add.reduceat(val, start)[g]
        roles = np.zeros((len(n), 5))
        roles[g, t["person"] % 5] = fractions
        np.testing.assert_allclose(roles.sum(1), 1)
        return roles

    direct = center(f["direct"])
    rate = ridge(f["team"], y, n > 0, ids, folds, 70, True)
    actor = ridge(direct, position, fit, ids[g], folds, 45)
    prices = given(f["team"], f["profile"], t["label"], y, n > 0, ids, folds, 70, True)
    shares = given(direct, center(f["hidden"]), t["label"][g], position, fit, ids[g], folds, 45, False)
    bank = {}
    for s in folds:
        bank[s, "direct"] = clean(rate[s]), shrink(actor[s][:, 0])
        for name, prob in p[s].items():
            sales = np.einsum("nk,nkd->nd", prob, prices[s])
            roles = np.einsum("nk,nk->n", prob[g], shares[s][:, :, 0])
            bank[s, name] = clean(sales), shrink(roles)
        updated, allocate = bank[s, "update"]
        bank[s, "chance"] = clean(rate[s]), allocate
        bank[s, "assign"] = updated, bank[s, "direct"][1]
        wrong = allocate[g, t["person"][t["wrong"]] % 5]
        reassigned = np.zeros_like(allocate)
        reassigned[g, t["person"] % 5] = wrong
        bank[s, "peer"] = updated, reassigned
        bank[s, "mix"] = tuple((a + b) / 2 for a, b in zip(bank[s, "direct"], bank[s, "update"], strict=True))
    return bank


def locate(t, p, out):
    y = np.eye(40)[t["label"]]
    for s, models in p.items():
        for task, axis in (("sector", 1), ("bearing", 2), ("range", 0)):

            def compress(a, axis=axis):
                return a if axis == 1 else a.reshape(-1, 10, 4).sum(2 if axis == 2 else 1)

            def loss(a):
                a = compress(a)
                return ((a - compress(y)) ** 2).sum(1), (a.argmax(1) == compress(y).argmax(1)).sum()

            new, correct = loss(models["update"])
            for ref in (
                "before",
                "reverse",
                "allies",
                "joint",
                "focus",
                "aimed",
                *(["frozen", "prior_turn", "mute", "angle_only"] if t["age"] else []),
            ):
                if s != "strict" and ref != "before":
                    continue
                old, ok = loss(models[ref])
                gain = old - new
                if t["age"] and task == "bearing" and s == "strict" and ref in ("before", "frozen"):
                    turn = dist(t["anchor"][:, 3], t["injured"][:, -1, 3]) >= 10
                    revised = compress(models["update"]).argmax(1)
                    prior = compress(models[ref]).argmax(1)
                    correct_bin = compress(y).argmax(1)
                    for sub, m in (("tracking", turn), ("stable", ~turn)):
                        out.append(
                            dict(
                                age=t["age"],
                                split=s,
                                task=task,
                                model="update",
                                ref=ref,
                                sub=sub,
                                n=m.sum(),
                                score=new[m].mean(),
                                old=old[m].mean(),
                                gain=gain[m].mean(),
                                previous=(prior[m] == correct_bin[m]).sum(),
                                correct=(revised[m] == correct_bin[m]).sum(),
                                **stats(t["frame"].iloc[m], gain[m]),
                            )
                        )
                out.append(
                    dict(
                        age=t["age"],
                        split=s,
                        task=task,
                        model="update",
                        ref=ref,
                        sub="origin",
                        n=len(new),
                        score=new.mean(),
                        old=old.mean(),
                        gain=gain.mean(),
                        previous=ok,
                        correct=correct,
                        **stats(t["frame"], gain),
                    )
                )


def scoring(t, bank, p, out):
    locate(t, p, out)
    n = t["size"]
    quiet = np.maximum.reduceat(t["now"][:, 6], t["begin"]) == 0
    full = (n == 4) & (t["other"] == 5)
    masks = dict(
        all=n > 0,
        quiet=quiet,
        choice=n > 1,
        full=full,
        short=n == 1,
        tracking=dist(t["anchor"][:, 3], t["injured"][:, -1, 3]) >= 10,
    )
    for split in t["folds"]:
        new = bank[split, "update"]
        for j, task in enumerate([*t["targets"], "win"]):
            win = task == "win"
            y = t["win"] if win else t["targets"][task]

            def score(bank_item, win=win, y=y, task=task, j=j):
                if win:
                    q = bank_item[0][:, -1]
                    return (q - y) ** 2, (q >= 0.5) == y
                if task == "fresh":
                    # An actor who is already shooting cannot be fresh.
                    # Move that invalid mass into the null bucket.
                    a, role = bank_item
                    q = role.copy()
                    h = t["now"][:, 6] > 0
                    q[t["g"][h], t["person"][h] % 5] = 0
                    c = q.sum(1)
                    adjusted = a.copy()
                    adjusted[:, j] = a[:, j] * c
                    bank_item = adjusted, q / np.maximum(c[:, None], 1e-8)
                return named(t, bank_item, task)[:2]

            loss, ok = score(new)
            controls = ["direct", "before"]
            if split == "strict" and task in ("reply", "safe", "fresh", "rescue", "win"):
                if t["age"] and task in ("reply", "safe", "win"):
                    controls += ["frozen", "prior_turn", "mute", "angle_only"]
                controls += ["reverse", "focus", "aimed", "allies", "joint", "uniform", "mix"]
                if not win:
                    controls += ["assign", "chance", "peer"]
            if split == "strict" and task in ("reply", "safe"):
                for k in ("direct", "update", "before"):
                    calls(t, bank[split, k], task, k, out)
            for ref in controls:
                old, prior = score(bank[split, ref])
                for sub, m in masks.items():
                    if sub != "all" and (
                        split != "strict" or ref not in ("direct", "before") or task not in ("reply", "safe")
                    ):
                        continue
                    if not m.any():
                        continue
                    gain = old[m] - loss[m]
                    total = new[0][:, j]
                    if task == "fresh":
                        allowed = t["now"][:, 6] == 0
                        total = total * np.add.reduceat(allowed * new[1][t["g"], t["person"] % 5], t["begin"])
                    out.append(
                        dict(
                            age=t["age"],
                            split=split,
                            task=task,
                            model="update",
                            ref=ref,
                            sub=sub,
                            n=m.sum(),
                            events=y[m].sum(),
                            old=old[m].mean(),
                            score=loss[m].mean(),
                            gain=gain.mean(),
                            previous=prior[m].sum(),
                            correct=ok[m].sum(),
                            expected=total[m].sum(),
                            **stats(t["frame"].iloc[m], gain),
                        )
                    )


def examples(t, bank, p):
    b = bank["strict", "update"]
    _, hit, score, who = named(t, b, "reply")
    base = bank["strict", "direct"]
    truth = t["label"] // 4
    change = (p["strict"]["before"].reshape(-1, 10, 4).sum(2).argmax(1) != truth) & (
        p["strict"]["update"].reshape(-1, 10, 4).sum(2).argmax(1) == truth
    )
    for reason, m in (
        ("turn", hit & change & t["targets"]["finish"]),
        ("trade", hit & t["targets"]["safe"]),
        ("rescue", hit & t["targets"]["rescue"]),
        ("long", hit & t["targets"]["fresh"] & t["targets"]["delayed"]),
        ("miss", ~hit),
    ):
        ids = np.flatnonzero(m & (t["size"] >= 2))
        if len(ids) == 0:
            continue
        u = np.arange(len(who))
        original = base[0][:, 0] * base[1][u, who % 5]
        k = ids[np.argmax(score[ids] - original[ids] + 0.25 * score[ids])]
        probs = [p["strict"][mode][k].reshape(10, 4).sum(1) for mode in ("before", "update")]
        print(
            t["age"],
            reason,
            t["frame"].iloc[k]["demo"],
            t["frame"].iloc[k]["round"],
            t["r"][k],
            t["tick"][k],
            slot(t["k"][k]),
            slot(t["v"][k]),
            slot(who[k]),
            "direct inferred safe",
            np.round([original[k], score[k], b[0][k, 2] * b[1][k, who[k] % 5]], 4),
            "origin before updated true",
            [int(DIRECTIONS[z.argmax()]) for z in probs],
            BEARING[t["label"][k]],
            "shot hit finish",
            [(int(t[key][k]) + t["age"]) if t[key][k] < 800 else None for key in ("shot", "lag", "kill")]
            if hit[k]
            else [],
            "won",
            t["win"][k],
            flush=True,
        )


def main():
    data = dataset()
    rows = []
    for age in (16, 0, 32):
        t = build(data, age)
        f = inputs(t)
        p = posterior(t, f)
        bank = predict(t, f, p)
        scoring(t, bank, p, rows)
        examples(t, bank, p)
        del t, f, p, bank
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "feldsparcue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
