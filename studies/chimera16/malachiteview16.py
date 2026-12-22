"""Malachite. Opening spacing, follow-up damage and exposure.

Retrospective development study. Select each round's first unique
opposing firearm damage, preplant after at least one second of play,
all ten alive one tick earlier. Include immediately fatal hits, no
follow-up, simultaneous subsequent damage and short rounds. Evaluate
both sides, each with one original participant and four friends.
Outputs are conditional on a particular opening matchup. Timing is
relative to first damage. Using the matchup is a spectator privilege,
not an advance alert or a claim of hearing or communication.

Primary: association of one-second-prior nearest teammate spacing
with a teammate damaging the same opponent during +1 to +64 ticks.
Contrast T and CT within the same opening fight. Gain in slope rows
is change in T-minus-CT event probability per 0.5 increase in their
difference of exp(-gap/600). The example change 1344 to 300 units on
one side has about this magnitude. Adjust context for map, clock, side,
both sides' gear, actor state, speed, clip proxy and prior shots.
Screen further adjusts for opening angle, opponent and ally distances,
shared axes and potential sightlines, including smoke and recent flash,
at -32 or -1. These later controls may include mediators. Role adds
which side landed first damage, a retrospective control only. Refit
coefficients across 1500 bootstrap draws of series. No causal reading.

Use pre-impact replay positions for geometry. Approximate eye-to-body
rays discount crouch height. Use aim cone of 53 degrees per side.
Active smoke ellipsoids ignore holes, walls and growth. Flash requires
a changed duration at a recorded detonation, still matching the current
report, with remaining duration above zero. These are availability
estimates, not rendered pixels or proof of what anyone saw.

The ranking test asks which friend first hurts the original opponent
given a unique first responder. Separately, the five-way response test
includes no intervention and uses every side. Score summed Brier.
Fits exclude the test event, both teams and additionally the map for
Strict. Intervals for prediction gains resample series at fixed scores.
Multiple contrasts are exploratory. Printed slots are 1-based and
absent events use 999. No held validation or confirmation data.

Audit and paired summaries use nearest friend at -64, with near meaning
<300 units. Paired requires a nearest-friend gap advantage of at least
300, comparing closer to farther side. Matched gear limits equipment
difference to <3000. Quiet requires no prior shot anywhere for one second.
Near seen/unseen and mutual use -1 estimates. Wall means a blocked ray.
Near smoke/flash require a clear static ray but may overlap each other.
Audit events are any reply, hits are nearest friend first, danger is
any friend hurt by the rival, first is a reply before danger. Alive
and dead separate replies strictly before/after the participant's death.
Same-tick ties count in neither. Late starts at +33. Fatal means death of
the participant through +64 including impact. Safe counts a reply with
no danger, lasting requires the responder alive at +64 or round end.
Uncommitted requires no gunshot by the responder in ticks -32 through 0.
No_prior excludes prior helper gunshots at -32..-1, living requires
both participants to survive the impact itself.

Distance includes equipment, motion and friendly distance. Angle adds
geometry to the opponent, Full adds visibility. Static omits smoke and
flash. No_gap drops explicit friendly spacing but retains angular cues
and proximity to the rival. Lag and Wrong replace rival geometry and
views with prior or reassigned versions. Both uses two sample times.
Any reports binary Brier on the summed response probability.
Confidence is a cutoff on the top unconditional friend probability among
these openings. Hits, fresh, late and alive refer to correct names,
danger to that named friend hurt even for false calls. Timing medians
in seconds among hits. Gain here is precision minus mean probability.

Race predicts which direction deals damage first between the four friends
and the original rival in +1..64, or neither (including ties). Multiply
refitted activity and conditional direction logistic forecasts using
means and maxima across friends. Neither receives the real opener role.
Direction scores only actual untied damage. Activity and direction use
binary Brier. Race_call threshold is >=.30 total (high), <.10 total
(low), >=.20 helpful first (support), or >=.20 rival first (exposure).
Hits and danger are observed counts for these two directions. All
secondary contrasts are exploratory and share the same development data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development
from ilmeniteview16 import choose, errors
from refugeflash16 import exposures, ray
from refugegrid16 import read
from refugeline16 import rays
from rippleflash16 import clock
from rotateroute16 import bootstrap
from scipy.special import softmax
from sight16 import TriangleMesh, rtcore_scene
from varisciteview16 import logistic


def collect():
    raw = read()
    ev = np.load(OUT / "popfire-local.npz")["events"]
    hp = ev[
        (ev[:, 4] == 1)
        & (ev[:, 5] == 0)
        & (ev[:, 6] > 0)
        & (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
    ]
    keys = []
    for rnd, b in pd.Series(hp[:, 0]).groupby(hp[:, 0]).indices.items():
        h = hp[b]
        first = h[h[:, 1] == h[:, 1].min()]
        if len(first) == 1:
            keys.append((rnd, first[0, 1]))
    pair = set(keys)
    where = {tick: i for i, tick in enumerate(raw["off"])}
    allow = np.array([(r, t) in pair for r, t in zip(raw["r"], raw["tick"], strict=True)])
    keep = allow & (raw["x"][:, where[-1], :, 5] > 0).all(1)
    z = {key: data[keep] for key, data in raw.items() if key != "off"}
    n = len(z["r"])
    print("unique first", len(pair), "preplant grid", allow.sum(), "5v5", n, flush=True)
    assert n == len(np.unique(z["r"]))
    q = np.arange(n)[:, None]
    actor = np.sort(np.c_[z["i"], z["j"]], axis=1)
    assert (actor // 5 == np.arange(2)).all()
    ids = np.arange(10)
    friends = ids[None, None, :] == actor[:, :, None]
    friend = np.where((~friends) & (ids[None, None, :] // 5 == np.arange(2)[None, :, None]))[2].reshape(n, 2, 4)
    opp = actor[:, ::-1]
    damage = np.full((n, 10, 10), 999)
    death = np.full((n, 10), 999)
    recent = np.zeros((n, 10), bool)
    recent0 = recent.copy()
    last = np.full(n, 999)
    shot = np.full((n, 10), 999)
    for k, (r, t) in enumerate(zip(z["r"], z["tick"], strict=True)):
        a, b = np.searchsorted(ev[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, amount = ev[a:b].T
        dt = tick - t
        cross = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        positive = cross & (gun == 1) & (kind == 0) & (amount > 0)
        assert (positive & (dt <= 0)).sum() == 1
        dead = (kind == 1) & (dt >= 0) & (j >= 0)
        np.minimum.at(death[k], j[dead], dt[dead])
        use = positive & (dt > 0)
        np.minimum.at(damage[k], (i[use], j[use]), dt[use])
        firing = (i >= 0) & (kind == 2) & (gun == 1)
        recent[k, i[firing & (dt < 0) & (dt >= -32)]] = True
        recent0[k, i[firing & (dt <= 0) & (dt >= -32)]] = True
        last[k] = (-dt[firing & (dt < 0)]).min(initial=999)
        fired = firing & (dt > 0)
        np.minimum.at(shot[k], i[fired], dt[fired])
    z.update(actor=actor, friend=friend, opp=opp, where=where, recent=recent, last=last)
    reply = damage[q[:, :, None], friend, opp[:, :, None]]
    caught = damage[q[:, :, None], opp[:, :, None], friend]
    lag = reply.min(2)
    attempt = (reply == lag[:, :, None]) & (reply <= 64)
    active = attempt.any(2)
    print("reply", active.sum(), "tie", (attempt.sum(2) > 1).sum(), flush=True)
    fall = death[q, actor]
    held = death[q[:, :, None], friend] > 64
    danger = caught.min(2)
    z.update(lag=lag, fall=fall, danger=danger, attempt=attempt)
    fresh = ~recent0[q[:, :, None], friend]
    z.update(fresh=fresh, prior=recent[q[:, :, None], friend], caught_slot=caught)
    y = dict(
        uncommitted=(attempt & fresh).any(2),
        safe=active & (danger > 64),
        shoot=shot[q[:, :, None], friend].min(2) <= 64,
        reply=active,
        early=lag <= 32,
        late=(lag > 32) & active,
        before=(lag < fall) & active,
        after=(lag > fall) & active,
        danger=danger <= 64,
        danger_first=(danger < lag) & (danger <= 64),
        first=(lag < danger) & active,
        lasting=(attempt & held).any(2),
        fatal=fall <= 64,
        alive_help=active & (fall > 64),
    )
    return z, y


def gap(z, off):
    x = z["x"][:, z["where"][off]]
    q = np.arange(len(x))[:, None]
    a = x[q, z["actor"]]
    h = x[q[:, :, None], z["friend"]]
    return np.linalg.norm(h[:, :, :, :3] - a[:, :, None, :3], axis=3)


def access(d, z, boxes, archive, off):
    r = z["r"]
    x = z["x"][:, z["where"][off]]
    q = np.arange(len(r))[:, None, None]
    friend = z["friend"]
    opponent = np.broadcast_to(z["opp"][:, :, None], friend.shape)
    actor = np.broadcast_to(z["actor"][:, :, None], friend.shape)

    def pairs(src, dst):
        a = x[q, src].reshape(-1, x.shape[-1])
        b = x[q, dst].reshape(-1, x.shape[-1])
        return a, b

    f, o = pairs(friend, opponent)
    _, p = pairs(friend, actor)
    direct = np.zeros(len(f))
    back = direct.copy()
    for name, idx in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        keep = (idx[:, None] * 8 + np.arange(8)).ravel()
        direct[keep] = rays(scene, f[keep], o[keep])
        back[keep] = rays(scene, o[keep], f[keep])
        del mesh, scene, tri
    smoke, _ = ray(f, o, np.repeat(boxes, 8, axis=0), np.repeat(z["tick"] + off, 8))
    duration, age, _, _ = clock(z, archive, -1 - off)
    flash = (duration > age / 64) & np.isclose(duration, x[:, :, 14])
    cloud = smoke.reshape(friend.shape)
    aim = degrees(x)
    toward = aim[q, friend, opponent]
    threat = aim[q, opponent, friend]
    wall = direct.reshape(friend.shape) > 0
    clear = wall & ~cloud & ~flash[q, friend]
    view = clear & (toward <= 53)
    exposed = (back.reshape(friend.shape) > 0) & ~cloud & ~flash[q, opponent] & (threat <= 53)

    def unit(v):
        return v / np.linalg.norm(v, axis=1).clip(1)[:, None]

    # Angular separation of friend and participant as seen from the rival.
    arc = (unit(f[:, :3] - o[:, :3]) * unit(p[:, :3] - o[:, :3])).sum(1).reshape(friend.shape)
    close = np.exp(-np.linalg.norm(f[:, :3] - o[:, :3], axis=1).reshape(friend.shape) / 700)

    def available(block, impair):
        forward = wall & ~block & ~(impair & flash[q, friend])
        sight = forward & (toward <= 53)
        hazard = (back.reshape(friend.shape) > 0) & ~block & ~(impair & flash[q, opponent]) & (threat <= 53)
        return [
            wall,
            forward,
            sight,
            hazard,
            block,
            impair & flash[q, friend],
            sight & (arc < 0.94),
            sight * np.exp(-toward / 10),
            sight & hazard,
            sight & ~hazard,
        ]

    empty = np.zeros_like(cloud)
    return dict(
        wall=wall,
        clear=clear,
        view=view,
        exposed=exposed,
        smoke=cloud,
        flash=flash[q, friend],
        static=np.stack(available(empty, False), axis=3),
        no_flash=np.stack(available(cloud, False), axis=3),
        no_smoke=np.stack(available(empty, True), axis=3),
        aim=np.exp(-toward / 18),
        danger=np.exp(-threat / 18),
        arc=arc,
        other=close,
        face=np.exp(-aim[q, friend, actor] / 45),
        cross=view & (arc < 0.94),
        seen=view * np.exp(-toward / 10),
        mutual=view & exposed,
        open_only=view & ~exposed,
        lateral=np.minimum(1, np.sqrt((1 - arc**2).clip(0)) * 3),
    )


def features(d, z):
    r = z["r"]
    boxes = exposures(d.iloc[r], z)
    files = list((OUT / "rippleflash_local").glob("*.npy"))
    assert len(files) == 83
    archive = np.vstack([np.load(file) for file in sorted(files)])
    now, old = [access(d, z, boxes, archive, t) for t in (-1, -32)]
    q = np.arange(len(r))[:, None]
    a = z["actor"]
    x = z["x"][:, z["where"][-1]]
    early = z["x"][:, z["where"][-32]]
    dist = gap(z, -1)
    then = gap(z, -64)
    f = z["friend"]

    def actor(m):
        return m[:, :, None] + np.zeros_like(dist)

    def get(m):
        return m[q[:, :, None], f]

    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    speed = np.linalg.norm(x[:, :, :2] - early[:, :, :2], axis=2) / 125
    movement = np.clip((then - dist) / 200, -1.5, 1.5)
    pre = np.stack(
        [
            np.ones_like(dist),
            get(ready),
            get(x[:, :, 5]) / 100,
            get(x[:, :, 7]) / 4500,
            get(speed),
            get(z["recent"]),
            actor(x[q, a, 7]) / 4500,
            actor(x[q, a, 5]) / 100,
            actor(z["recent"][q, a]),
            actor(a >= 5),
        ],
        3,
    )
    z["cov"] = np.stack(
        [
            x[:, :, 7].reshape(len(r), 2, 5).sum(2) / 10000,
            ready.reshape(len(r), 2, 5).sum(2),
            x[q, a, 5] / 100,
            x[q, a, 7] / 4500,
            speed[q, a],
            z["recent"][q, a],
            ready[q, a],
            get(z["recent"]).sum(2),
            get(speed).mean(2),
        ],
        2,
    )
    position = np.stack(
        [np.exp(-then / 600), np.exp(-dist / 600), dist / 3000, movement, dist == dist.min(2, keepdims=True)], 3
    )

    def stack(source, keys):
        return np.stack([source[j] for j in keys], axis=3)

    angle = ["other", "aim", "danger", "arc", "face", "lateral"]
    visible = ["wall", "clear", "view", "exposed", "smoke", "flash", "cross", "seen", "mutual", "open_only"]
    z.update(screen=now, past=old, then=then, dist=dist)
    a = stack(now, angle)
    b = stack(now, visible)
    combined = np.concatenate([a, b], 3)
    lag = stack(old, angle + visible)
    zz = dict(
        base=[pre],
        distance=[pre, position],
        angle=[pre, position, a],
        full=[pre, position, combined],
        lag=[pre, position, lag],
        wrong=[pre, position, np.roll(combined, 1, axis=2)],
        no_gap=[pre, combined],
        both=[pre, position, lag, combined],
    )
    for key in ("static", "no_flash", "no_smoke"):
        zz[key] = [pre, position, a, now[key]]
    return {k: np.concatenate(v, 3) for k, v in zz.items()}


def slopes(d, z, y, rows):
    r = z["r"]
    n = len(r)
    arena = pd.get_dummies(d["map"].iloc[r], dtype=float).to_numpy()

    def delta(value):
        return value[:, 0].astype(float) - value[:, 1]

    def proj(data):
        fields = ["view", "exposed", "smoke", "flash", "cross", "open_only"]
        summary = np.stack(
            [data[k].sum(2) for k in fields] + [data[k].max(2) for k in ("seen", "danger", "other", "face", "lateral")],
            2,
        )
        return delta(summary)

    closeness = np.exp(-z["then"].min(2) / 600)
    clock_s = (z["tick"] - z["start"]) / 64
    context = np.column_stack([2 * delta(closeness), arena, clock_s / 100, delta(z["cov"])])
    first = z["i"] < 5
    design = dict(
        context=context,
        old=np.c_[context, proj(z["past"])],
        screen=np.c_[context, proj(z["screen"])],
        role=np.c_[context, proj(z["screen"]), first],
    )
    groups = pd.factorize(d.series.iloc[r])[0]
    m = groups.max() + 1
    wt = np.random.default_rng(64).multinomial(m, np.ones(m) / m, size=1500)
    label = np.column_stack([delta(arr) for arr in y.values()])
    for name, x in design.items():
        # Sufficient statistics per series, then draw whole series with replacement.
        xtx = np.stack([x[groups == j].T @ x[groups == j] for j in range(m)])
        xty = np.stack([x[groups == j].T @ label[groups == j] for j in range(m)])

        def fit(w, xtx=xtx, xty=xty):
            xx = np.tensordot(w, xtx, axes=1)
            xy = np.tensordot(w, xty, axes=1)
            return np.einsum("...k,...kd->...d", np.linalg.pinv(xx, hermitian=True)[..., 0, :], xy)

        slope = fit(np.ones(m))
        lo, hi = np.quantile(fit(wt), [0.025, 0.975], axis=0)
        for j, key in enumerate(y):
            rows.append(
                dict(task="slope", outcome=key, scope=name, n=n, series=m, gain=slope[j], low=lo[j], high=hi[j])
            )
    gap = z["then"].min(2)
    close = gap.argmin(1)
    spread = np.abs(delta(gap))
    ix = np.arange(n)
    seen = z["screen"]["view"].any(2)
    kit = z["cov"][:, :, 0]
    views = np.stack([seen[ix, close], seen[ix, 1 - close]], 1)
    for name, mask in dict(
        adv=spread >= 300,
        matched_gear=(spread >= 300) & (np.abs(delta(kit)) < 0.3),
        no_view=(spread >= 300) & ~seen.any(1),
        both_view=(spread >= 300) & seen.all(1),
        near_view=(spread >= 300) & views[:, 0] & ~views[:, 1],
        far_view=(spread >= 300) & ~views[:, 0] & views[:, 1],
        quiet=(spread >= 300) & (z["last"] > 64),
    ).items():
        if mask.sum() < 10:
            continue
        ci = bootstrap(d, r[mask])
        for key, v in y.items():
            a = v[ix, close][mask]
            b = v[ix, 1 - close][mask]
            rows.append(
                dict(
                    task="paired",
                    outcome=key,
                    scope=name,
                    n=mask.sum(),
                    hits=a.sum(),
                    old=b.sum(),
                    **ci(a.astype(float) - b),
                )
            )


def refit(d, z, xx, rows):
    r = z["r"]
    attempt = z["attempt"]
    active = attempt.any(2)
    assert (attempt.sum(2) <= 1).all()
    n = len(r)
    target = np.concatenate([attempt, (~active)[:, :, None]], 2).reshape(-1, 5)
    x = {key: np.pad(arr.reshape(n * 2, 4, -1), ((0, 0), (0, 1), (0, 0))) for key, arr in xx.items()}
    roles = np.stack([z["j"] < 5, z["j"] >= 5], 1)
    # Do not input role to models. Only used in the separate scoring breakdown.
    scopes = dict(
        all=np.ones((n, 2), bool),
        defending=roles,
        attacking=~roles,
        obstructed=(z["screen"]["smoke"] | z["screen"]["flash"]).any(2),
        no_prior=~z["prior"].any(2),
        living=np.repeat((z["fall"] > 0).all(1)[:, None], 2, axis=1),
        quiet=np.repeat((z["last"] > 64)[:, None], 2, axis=1),
    )
    idx = np.arange(len(target))
    for split in ("teams", "strict"):
        predictions = {k: np.zeros((len(target), 4)) for k in x}
        for tr, te in partners(d, r, 0, "both", split == "strict"):
            train = tr.repeat(2)
            test = te.repeat(2)
            for name, matrix in x.items():
                w = choose(matrix[train], target[train], l2=10)
                predictions[name][test] = softmax(matrix[test] @ w, axis=1)[:, :4]
        for task in ("reply", "rank"):
            for group, mask in scopes.items():
                sel = (mask & (active if task == "rank" else True)).ravel()
                if sel.sum() < 15:
                    continue
                ci = bootstrap(d, r.repeat(2)[sel])
                pairs = [
                    ("full", "angle"),
                    ("full", "distance"),
                    ("full", "wrong"),
                    ("full", "lag"),
                    ("full", "no_gap"),
                    ("distance", "base"),
                    ("both", "full"),
                ]
                if group in ("all", "obstructed") and task == "reply":
                    pairs += [("full", "static"), ("full", "no_flash"), ("full", "no_smoke")]
                if group not in ("all", "obstructed"):
                    pairs = pairs[:2]
                for new, ref in pairs:
                    hits = []
                    loss = []
                    for name in (new, ref):
                        p = predictions[name]
                        ok = target[idx, p.argmax(1)]
                        hits.append(ok[sel].sum())
                        loss.append((1 - ok.astype(float) if task == "rank" else errors(p, target[:, :4]))[sel])
                    rows.append(
                        dict(
                            task=task,
                            scope=group,
                            split=split,
                            n=sel.sum(),
                            events=active.ravel()[sel].sum(),
                            model=new,
                            ref=ref,
                            hits=hits[0],
                            old=hits[1],
                            loss=loss[0].mean(),
                            **ci(loss[1] - loss[0]),
                        )
                    )
        for group, mask in scopes.items():
            sel = mask.ravel()
            ci = bootstrap(d, r.repeat(2)[sel])
            for ref in ("angle", "distance", "static", "no_gap"):

                def binary(name, active=active, predictions=predictions):
                    return (predictions[name].sum(1) - active.ravel()) ** 2

                rows.append(
                    dict(
                        task="any",
                        scope=group,
                        split=split,
                        n=sel.sum(),
                        model="full",
                        ref=ref,
                        loss=binary("full")[sel].mean(),
                        **ci((binary(ref) - binary("full"))[sel]),
                    )
                )
        if split == "teams":
            name = predictions["full"].argmax(1)
            conf = predictions["full"].max(1)
            for cut in [0, 0.05, 0.1, 0.2, 0.3, 0.4]:
                sel = conf >= cut
                if not sel.any():
                    continue
                yes = target[idx, name]
                timing = z["lag"].ravel()[sel & yes]
                fresh = z["fresh"].reshape(-1, 4)[idx, name]
                danger = z["caught_slot"].reshape(-1, 4)[idx, name]
                rows.append(
                    dict(
                        task="confidence",
                        model="full",
                        cut=cut,
                        n=sel.sum(),
                        fresh=(sel & yes & fresh).sum(),
                        late=(timing > 32).sum(),
                        alive=(sel & yes & (z["lag"] < z["fall"]).ravel()).sum(),
                        danger=(sel & (danger <= 64)).sum(),
                        seconds=np.median(timing) / 64 if len(timing) else np.nan,
                        hits=yes[sel].sum(),
                        estimate=conf[sel].mean(),
                        observed=yes[sel].mean(),
                        **bootstrap(d, r.repeat(2)[sel])((yes - conf)[sel]),
                    )
                )


def diagnose(d, z, y, rows):
    n = len(z["r"])
    k = np.arange(n)[:, None]
    slot = np.arange(2)
    nearest = z["then"].argmin(2)
    now = z["screen"]

    def at(v):
        return v[k, slot, nearest]

    viewed = at(now["view"])
    clear = at(now["clear"])
    cross = at(now["cross"])
    exposed = at(now["exposed"])
    wall = at(now["wall"])
    near = z["then"].min(2) < 300
    aid = at(z["attempt"])
    backup = (now["view"] & ~(np.arange(4) == nearest[:, :, None])).any(2)
    danger = z["danger"] <= 64
    for label, mask in dict(
        all=near | ~near,
        near=near,
        distant=~near,
        near_seen=near & viewed,
        near_unseen=near & ~viewed,
        near_wall=near & ~wall,
        near_flank=near & viewed & ~exposed,
        near_cross=near & cross,
        near_mutual=near & viewed & exposed,
        near_smoke=near & wall & at(now["smoke"]),
        near_flash=near & wall & at(now["flash"]),
        near_off_axis=near & clear & ~viewed,
        far_seen=~near & viewed,
        replacement=~viewed & backup,
        none=~viewed & ~backup,
    ).items():
        if not mask.any():
            continue
        timing = z["lag"][mask & y["reply"]]
        rows.append(
            dict(
                task="audit",
                scope=label,
                n=mask.sum(),
                events=y["reply"][mask].sum(),
                hits=aid[mask].sum(),
                late=y["late"][mask].sum(),
                alive=y["before"][mask].sum(),
                dead=y["after"][mask].sum(),
                danger=danger[mask].sum(),
                first=y["first"][mask].sum(),
                fatal=y["fatal"][mask].sum(),
                wins=y["win"][mask].sum(),
                seconds=np.median(timing) / 64 if len(timing) else np.nan,
            )
        )
    for reason, mask in dict(
        ready=near & viewed & aid & y["before"] & y["lasting"] & y["uncommitted"] & (z["lag"] >= 16),
        exposed=near & viewed & exposed & y["danger_first"] & ~aid & (at(z["caught_slot"]) == z["danger"]),
        alternative=near & ~viewed & backup & y["before"] & ~aid & (now["view"] & z["attempt"]).any(2),
    ).items():
        if not mask.any():
            continue
        a, b = np.argwhere(mask)[0]
        meta = d.iloc[z["r"][a]]
        print(
            reason,
            meta["map"],
            "round",
            meta["round"],
            "tick",
            z["tick"][a],
            "actor/rival/nearest",
            z["actor"][a, b] + 1,
            z["opp"][a, b] + 1,
            at(z["friend"])[a, b] + 1,
            "gap",
            round(z["then"][a, b].min()),
            "possible",
            z["friend"][a, b, now["view"][a, b]] + 1,
            "reply",
            z["friend"][a, b, z["attempt"][a, b]] + 1,
            "dealt opening",
            z["actor"][a, b] == z["i"][a],
            "win",
            y["win"][a, b],
            "lag/fall/danger",
            z["lag"][a, b],
            z["fall"][a, b],
            z["danger"][a, b],
            flush=True,
        )


def race(d, z, xx, y, rows):
    """Does a clear line indicate who hits first, or just an exchange?"""
    r = z["r"]
    n = len(r)
    # Compare earliest same-opponent damage in each direction. Help
    # by one teammate can beat a shot at another. Do not drop ties
    # when estimating event probabilities.
    help_first = y["first"].ravel()
    incoming = y["danger_first"].ravel()
    race = help_first | incoming
    target = np.c_[help_first, incoming]
    print("race", help_first.sum(), incoming.sum(), "ties", (y["reply"] & (z["lag"] == z["danger"])).sum(), flush=True)
    # Pool each actor's friends, excluding sign and index of actual
    # shooter. Pooled maximal angles can belong to different people.
    names = ("distance", "angle", "full", "static", "no_gap")
    bank = {}
    for key in names:
        x = xx[key].reshape(2 * n, 4, -1)
        bank[key] = np.c_[x.mean(1), x.max(1)[:, 1:]]
    for split in ("teams", "strict"):
        risk = {name: np.zeros(len(race)) for name in bank}
        direction = {name: np.zeros(len(race)) for name in bank}
        for tr, te in partners(d, r, 0, "both", split == "strict"):
            train = tr.repeat(2)
            test = te.repeat(2)
            for key, matrix in bank.items():
                risk[key][test] = logistic(matrix, train, race, test)
                direction[key][test] = logistic(matrix, train & race, help_first, test)
        full = {name: np.c_[f, 1 - f] * risk[name][:, None] for name, f in direction.items()}
        for task, label, sel, p in [
            ("race", target, np.ones(len(race), bool), full),
            ("activity", race, np.ones(len(race), bool), risk),
            ("direction", help_first, race, direction),
        ]:
            ci = bootstrap(d, r.repeat(2)[sel])

            def loss(v, task=task, label=label, sel=sel):
                return errors(v, label)[sel] if task == "race" else (v - label)[sel] ** 2

            direct = loss(p["full"])
            for key in names:
                if key == "full":
                    continue
                rows.append(
                    dict(
                        task=task,
                        scope="all",
                        split=split,
                        n=sel.sum(),
                        events=(race if task == "activity" else help_first)[sel].sum(),
                        model="full",
                        ref=key,
                        loss=direct.mean(),
                        **ci(loss(p[key]) - direct),
                    )
                )
        if split == "teams":
            q = full["full"]
            for key, mask in dict(
                high=risk["full"] >= 0.30, low=risk["full"] < 0.10, support=q[:, 0] >= 0.20, exposure=q[:, 1] >= 0.20
            ).items():
                if mask.sum() < 10:
                    continue
                rows.append(
                    dict(
                        task="race_call",
                        scope=key,
                        n=mask.sum(),
                        hits=help_first[mask].sum(),
                        danger=incoming[mask].sum(),
                        estimate=q[mask, 0].mean(),
                        other_estimate=q[mask, 1].mean(),
                        alive=(help_first & y["before"].ravel())[mask].sum(),
                        fatal=y["fatal"].ravel()[mask].sum(),
                        wins=y["win"].ravel()[mask].sum(),
                    )
                )


def main():
    d = development()[0]
    z, y = collect()
    win = d.win.to_numpy(int)[z["r"]].astype(bool)
    y["win"] = np.stack([win, ~win], axis=1)
    x = features(d, z)
    rows = []
    diagnose(d, z, y, rows)
    slopes(d, z, y, rows)
    refit(d, z, x, rows)
    race(d, z, x, y, rows)
    pd.DataFrame(rows).to_csv(OUT / "malachiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
