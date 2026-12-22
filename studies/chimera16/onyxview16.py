"""Onyx. Does staggered exposure predict both friends staying alive?

Retrospective development spectator study. A fresh preplant opposing
gun injury identifies the shooter and victim. Nominate one teammate
from the last pre-impact tick: closest friend with a possible screen
of the shooter, otherwise nearest friend to the victim. Keep this
assignment fixed, including after another teammate enters the fight.
Require shooter could see victim just before injury. The +16 checkpoint
requires all three still alive then, preplant. This selects survivors.
We cannot infer deliberate cooperation or the effect of changing play.

Primary contrast is two-second joint survival of victim and friend
from +16 to +144, among checkpoints with the friend exposed to
the shooter. Contrast having only that friend exposed with having
both exposed. Short rounds count as observed without further deaths.
Outcomes may overlap between fresh injuries. Compare same-window
earlier motion, earlier fire, equipment, side, clock and prior exposure.
Recompute after accounting for HP, exchanges and motion through +16.
Further restrict to prior screens, new exposures and static line
changes reproduced by moving the victim with shooter pose held fixed.
The latter can support a geometry interpretation, not a causal one.

Four static rays plus a smoke ellipsoid approximation, 53-degree aim
threshold and estimated remaining flash based on a detonation-linked
duration change give possible screens. They ignore scope, real pixels,
holes and attention. Use the end of tick 16 for the checkpoint.
Never use positions, movement or outcomes after the checkpoint in
features. Fits and assignment tests are development diagnostics only.

Help, cost and repeat are positive opposing gun HP during ticks 17..80,
respectively friend to shooter, shooter to friend, shooter to victim.
Clean means help arrives before either incoming hit. Both means survival
through +144 or round end. Safe combines help and Both, Swing combines
Both and opponent dying, Win is round victory. Profiles list raw counts
with turn and travel means in degrees and game units. Post exposure is
at +16 and earlier information at -1 unless noted. A handoff here means
only a change in the opponent's potential view of the injured player.

Contrast uses a ridge-stabilized linear probability model. Gain is the
coefficient for only the friend exposed versus both. Raw is unadjusted,
Adjust includes only pre-injury controls. Health and Movement each add
one group through the decision, Updated adds all including prior damage
links. These can be mediators. First retains first eligible per round.
Victim_motion compares overlap with static line breaks reproduced by
moving only the victim but not by moving only the shooter. No_exchange
excludes helper-shooter damage links from -16 through +16.

Response compares firing during -32..-17, -16..-1 and 1..16, skipping
the impact tick. Aim is exp(-angle/18) to the shooter. Response and Peer
rescale absolute yaw and horizontal displacement to a 16-tick interval.
For Peer, earlier/later columns are the nominated friend's and another
same-fight live friend's changes. The latter had no possible view at -1.
Choose by proximity in shooter and victim distance, aim and speed.
Similar requires distances to shooter within 400 units, angles within
30 degrees and prior travel within 30 units (Tight uses 10). Acceleration
and Brake subtract the earlier change from the later change for firing
rate and travel respectively. These associations can reflect a fight
already underway and do not establish an onset of intent.

Forecast uses clipped ridge predictions. Training excludes test series,
both teams, event and additionally map in Strict. Motion includes updated
orientation and positions, firing and equipment. Line adds both players'
screen statuses. Full adds overlap products. Wrong uses a different live
friend's updated indicators when possible, Lag earlier screens, History
adds intermediate screens. Gains are Brier reductions. Call takes first
threshold by round, delayed requires at least 32 ticks from the forecast.
Lead is median seconds among hits, protected counts hits with both alive.
Call gain is observed minus predicted. Resample series at fixed predictions,
refitting contrast models. Secondary contrasts are exploratory. Examples
print 1-based slots and ticks relative to the injury, 999 when absent.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development
from refugeflash16 import exposures, ray
from refugegrid16 import read
from refugeline16 import rays
from rippleflash16 import clock
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, rtcore_scene
from varisciteview16 import ridge


def cohort(d):
    data = read()
    w = {dt: j for j, dt in enumerate(data["off"])}
    n = len(data["r"])
    u = np.arange(n)
    i, j = data["i"], data["j"]
    slots = np.arange(10)
    ally = (slots // 5 == j[:, None] // 5) & (slots != j[:, None])
    x = data["x"]
    live = x[:, w[-1], :, 5] > 0
    allies = ally & live
    take = live[u, i] & live[u, j] & allies.any(1)
    print("episodes", n, "eligible before", take.sum(), flush=True)
    z = {k: v[take] for k, v in data.items() if k != "off"}
    z["starters"] = allies[take]
    z["w"] = w
    return z


def screens(d, z):
    x = z["x"]
    w = z["w"]
    last = z["tick"] + 17
    # The two smoke lookups are exact at each sampled clock.
    frame = d.iloc[z["r"]]
    oldboxes = exposures(frame, z)
    boxes = exposures(frame, dict(tick=last))
    files = sorted((OUT / "rippleflash_local").glob("*.npy"))
    assert len(files) == 83
    archive = np.vstack([np.load(f) for f in files])
    n = len(x)
    u = np.arange(n)
    i, j = z["i"], z["j"]
    # Consider victim and the four original teammates in slot order.
    side = j[:, None] // 5 * 5 + np.arange(5)
    src = np.broadcast_to(i[:, None], side.shape)

    def pack(off):
        player = x[:, w[off]]
        duration, age, _, _ = clock(z, archive, -1 - off)
        blind = (duration > age / 64) & np.isclose(duration, player[:, :, 14])
        return player[u, i], player[u[:, None], side], blind

    ticks = (-16, -1, 8, 16)
    pose = {t: pack(t) for t in ticks}
    banks = {}
    for dt in ticks:
        a, b, f = pose[dt]
        theta = degrees(x[:, w[dt]])
        aim = theta[u[:, None], side, src]
        threat = theta[u[:, None], src, side]
        smoke = ray(
            np.repeat(a, 5, axis=0),
            b.reshape(n * 5, -1),
            np.repeat(oldboxes if dt < 0 else boxes, 5, axis=0),
            np.repeat(z["tick"] + dt, 5),
        )[0].reshape(n, 5)
        banks[dt] = dict(
            aim=aim,
            threat=threat,
            smoke=smoke,
            blind=f[u[:, None], side],
            stun=f[u, i, None],
            see=np.zeros((n, 5), bool),
            open=np.zeros((n, 5), bool),
        )
    frozen = {k: np.zeros((n, 5), bool) for k in ("player", "shooter", "prior")}
    for name, idx in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for dt in ticks:
            shooter, target, _ = pose[dt]
            a = np.repeat(shooter[idx], 5, axis=0)
            b = target[idx].reshape(len(idx) * 5, -1)
            banks[dt]["open"][idx] = (rays(scene, a, b) > 0).reshape(-1, 5)
            banks[dt]["see"][idx] = (rays(scene, b, a) > 0).reshape(-1, 5)
        for k, s, p in [("player", -1, 16), ("shooter", 16, -1), ("prior", -16, -1)]:
            a = np.repeat(pose[s][0][idx], 5, axis=0)
            b = pose[p][1][idx].reshape(len(idx) * 5, -1)
            frozen[k][idx] = (rays(scene, a, b) > 0).reshape(-1, 5)
        del mesh, scene, tri
    for bank in banks.values():
        bank["view"] = bank["see"] & ~bank["smoke"] & ~bank["blind"] & (bank["aim"] <= 53)
        bank["danger"] = bank["open"] & ~bank["smoke"] & ~bank["stun"] & (bank["threat"] <= 53)
    # Use only pre-impact states to nominate a helper.
    old = banks[-1]
    p = pose[-1][1]
    dist = np.linalg.norm(p[:, :, :3] - p[u, j % 5, None, :3], axis=2)
    valid = z["starters"][u[:, None], side]
    key = np.where(valid, dist + 100000 * (~old["view"]), np.inf)
    h = key.argmin(1)
    helper = side[u, h]
    assert valid[u, h].all()
    z.update(helper=helper, prior_gap=dist[u, h], frozen=frozen, bank=banks)
    live = x[:, w[16], :, 5] > 0
    before = old["danger"][u, j % 5]
    active = live[u, i] & live[u, j] & live[u, helper] & (z["plant"] > z["tick"] + 16)
    print("visible beforehand", before.sum(), "active", active.sum(), "both", (before & active).sum(), flush=True)
    return before & active


def events(d, z):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    n = len(z["r"])
    earlier, before, after = np.zeros((3, n, 3), bool)
    link = np.zeros((n, 2), bool)
    harm = np.full((n, 4), 999)
    death = np.full((n, 3), 999)
    for q, r in enumerate(z["r"]):
        a, b = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, val = raw[a:b].T
        dt = tick - z["tick"][q]
        rival, victim, helper = z["i"][q], z["j"][q], z["helper"][q]
        fire = (gun == 1) & (kind == 2)
        hit = (gun == 1) & (kind == 0) & (val > 0)
        for m, who in enumerate((rival, victim, helper)):
            fired = fire & (i == who)
            earlier[q, m] = (fired & (dt >= -32) & (dt < -16)).any()
            before[q, m] = (fired & (dt >= -16) & (dt < 0)).any()
            after[q, m] = (fired & (dt >= 1) & (dt <= 16)).any()
            death[q, m] = dt[(kind == 1) & (j == who) & (dt > 16)].min(initial=999)
        for m, (s, t) in enumerate([(helper, rival), (rival, helper), (rival, victim), (victim, rival)]):
            v = hit & (i == s) & (j == t)
            harm[q, m] = dt[v & (dt > 16)].min(initial=999)
            if m < 2:
                link[q, m] = (v & (dt >= -16) & (dt <= 16)).any()
    h, g, v, _ = harm.T
    foe, patient, friend = death.T
    both = (patient > 144) & (friend > 144)
    z.update(shot_prev=earlier, shot0=before, shot1=after, link=link, damage=harm, death=death)
    return dict(
        both=both,
        help=h <= 80,
        cost=g <= 80,
        repeat=v <= 80,
        safe=(h <= 80) & both,
        clean=(h <= 80) & (h < np.minimum(g, v)),
        victim=patient > 144,
        helper=friend > 144,
        remove=foe <= 144,
        swing=(foe <= 144) & both,
        win=d.win.to_numpy(int)[z["r"]] == (z["j"] < 5),
    )


def design(d, z):
    n = len(z["r"])
    u = np.arange(n)
    ids = np.c_[z["i"], z["j"], z["helper"]]
    r, v, h = ids.T
    w = z["w"]
    x = z["x"]
    bank = z["bank"]

    def role(dt):
        return x[u[:, None], w[dt], ids]

    def loadout(dt):
        q = role(dt)
        return np.c_[
            q[:, :, 5] / 100, q[:, :, 6] / 100, q[:, :, 7] / 5000, (q[:, :, 8] > 0) & (q[:, :, 9] == 0), q[:, :, 11]
        ]

    def kin(lo, hi):
        a, b = role(lo), role(hi)
        dv = b[:, :, :2] - a[:, :, :2]
        vel = np.linalg.norm(dv, axis=2) / 60

        def move_to(who, other):
            position = a[:, other, :2] - a[:, who, :2]
            return (position * dv[:, who]).sum(1) / np.linalg.norm(position, axis=1).clip(1) / 60

        turn = np.abs((b[:, :, 3] - a[:, :, 3] + 180) % 360 - 180) / 90
        return np.c_[vel, move_to(1, 0), move_to(2, 0), move_to(0, 1), move_to(2, 1), turn]

    def point(dt, which):
        b = bank[dt]
        return np.stack([b[k][u, which % 5] for k in ("view", "danger", "smoke", "blind", "open", "see")], 1)

    def orientation(dt, which):
        b = bank[dt]
        v = b["aim"][u, which % 5]
        a = b["threat"][u, which % 5]
        pose = role(dt)
        dist = np.linalg.norm(pose[:, 0, :3] - x[u, w[dt], which, :3], axis=1)
        return np.c_[np.exp(-dist / 700), np.exp(-v / 18), np.exp(-a / 18)]

    def flags(dt):
        return np.c_[point(dt, v), point(dt, h), bank[dt]["stun"]]

    # Controls intentionally include movements and prior geometry,
    # but current gunsight status enters only the extended models.
    clock = (z["tick"] - z["start"]) / 6400
    side = v < 5
    live = x[:, w[-1], :, 5] > 0
    team = v[:, None] // 5 == np.arange(10) // 5
    friends = (live & team).sum(1)
    enemies = (live & ~team).sum(1)
    gap = np.exp(-z["prior_gap"] / 450)
    initial = np.c_[
        np.ones(n),
        side,
        clock,
        clock * side,
        friends,
        enemies,
        gap,
        loadout(-1),
        kin(-16, -1),
        z["shot0"],
        flags(-1),
        orientation(-1, h),
        orientation(-1, v),
    ]
    update = np.c_[
        initial, loadout(16), kin(-1, 16), z["shot1"], z["link"], z["dmg"] / 100, orientation(16, v), orientation(16, h)
    ]

    def overlap(dt):
        a, b = point(dt, v), point(dt, h)
        j = a[:, 1]
        k = b[:, 1]
        s = b[:, 0]
        return np.c_[j & k, ~j & k, s & j, s & ~j, ~j & k & s]

    # Slot reassignment only among other live teammates. Use same
    # actor when no alternative exists. Keep victim and gear fixed.
    cand = (team & (x[:, w[16], :, 5] > 0)) & (np.arange(10) != h[:, None]) & (np.arange(10) != v[:, None])
    peer = np.where(cand.any(1), cand.argmax(1), h)
    now = np.c_[update, flags(16)]
    prob = np.c_[now, overlap(16)]
    motion = np.c_[update, point(16, v), point(16, peer), bank[16]["stun"]]
    # Same assignment without actual updated helper sight.
    masks = dict(
        available=point(-1, h)[:, 0],
        fresh=~z["link"].any(1),
        quiet=~z["shot0"][:, 2],
        actor_control=peer != h,
        opening=live.all(1),
        unmixed=friends == 5,
    )
    exposure = np.c_[point(16, v)[:, 1], point(16, h)[:, 1]]
    protected = ~exposure[:, 0]
    own = ~z["frozen"]["player"][u, v % 5]
    moved = ~z["frozen"]["shooter"][u, v % 5]
    z.update(
        masks=masks,
        exposure=exposure,
        shield=protected,
        own=own,
        away=moved,
        overlap8=overlap(8)[:, 0],
        prior=point(-1, h)[:, 1],
        weapon=z["shot1"][:, 2],
        view16=point(16, h)[:, 0],
        shift=~point(16, v)[:, 4],
        oldaim=orientation(-1, h)[:, 1],
        aim=orientation(16, h)[:, 1],
        delta=kin(-1, 16)[:, 2],
        turn=kin(-1, 16)[:, -1],
    )
    z.update(aim_before=orientation(-16, h)[:, 1], speed_before=kin(-16, -1)[:, 2], gun0=kin(-16, -1)[:, -1])
    old = flags(-16)
    slope = np.c_[update, flags(-16), overlap(-16)]
    # At this landmark all designated roles survived. Do not condition
    # the earlier cue-reaction audit on future outcomes.
    return dict(
        frozen=initial,
        motion=update,
        line=now,
        full=prob,
        wrong=motion,
        lag=slope,
        history=np.c_[prob, old, flags(8), overlap(8)],
    )


def associations(d, z, y, rows):
    # Distinguish an exposure of both friends from seeing just the
    # candidate. The actual opponent must be able to see the candidate.
    r = z["r"]
    u = np.arange(len(r))
    v, h, s = z["j"], z["helper"], z["i"]
    overlap, zopen = z["exposure"].T
    prior = z["prior"]
    hand = ~overlap
    wall = z["shift"]
    hp = z["x"][u, z["w"][16], v, 5] / 100
    old = z["x"][:, z["w"][-1]]
    gap = np.exp(-z["prior_gap"] / 450)
    vdist = np.linalg.norm(old[u, s, :3] - old[u, v, :3], axis=1)
    hdist = np.linalg.norm(old[u, s, :3] - old[u, h, :3], axis=1)

    def speed(dt, player):
        start, end = dt
        return np.linalg.norm(z["x"][u, z["w"][end], player, :2] - z["x"][u, z["w"][start], player, :2], axis=1) / 60

    pre = np.c_[
        np.ones(len(r)),
        v < 5,
        (z["tick"] - z["start"]) / 6400,
        gap,
        np.exp(-vdist / 700),
        np.exp(-hdist / 700),
        prior,
        z["masks"]["available"],
        z["oldaim"],
        old[u, v, 5] / 100,
        old[u, h, 5] / 100,
        old[u, s, 7] / 5000,
        old[u, h, 7] / 5000,
        z["shot0"],
        speed((-16, -1), v),
        speed((-16, -1), h),
    ]
    post = np.c_[
        pre, hp, z["shot1"], z["link"].any(1), speed((-1, 16), v), speed((-1, 16), h), speed((-1, 16), s), z["aim"]
    ]
    earliest = np.zeros(len(r), bool)
    earliest[np.unique(r, return_index=True)[1]] = True
    tests = dict(
        health=(zopen, np.c_[pre, hp]),
        movement=(zopen, np.c_[pre, speed((-1, 16), v), speed((-1, 16), h), speed((-1, 16), s)]),
        first=(zopen & earliest, pre),
        prior_motion=(zopen & z["frozen"]["prior"][u, v % 5], pre),
        raw=(zopen, np.ones((len(r), 1))),
        adjust=(zopen, pre),
        updated=(zopen, post),
        screen=(zopen & z["masks"]["available"], pre),
        exposed_before=(zopen & prior, pre),
        new=(zopen & ~prior, pre),
        victim_motion=(zopen & ((~hand) | (wall & z["own"] & ~z["away"])), pre),
        no_exchange=(zopen & z["masks"]["fresh"], pre),
    )
    for name, (mask, cov) in tests.items():
        if min(hand[mask].sum(), (~hand[mask]).sum()) < 10:
            continue
        group = pd.factorize(d.series.iloc[r[mask]])[0]
        m = group.max() + 1
        weights = np.random.default_rng(32).multinomial(m, np.ones(m) / m, size=1000)
        x = np.c_[hand, cov][mask]
        label = np.column_stack(list(y.values()))[mask]
        a = np.stack([x[group == i].T @ x[group == i] for i in range(m)])
        b = np.stack([x[group == i].T @ label[group == i] for i in range(m)])
        # Stabilize rare cells with a small common ridge on nuisance
        # controls only. Intercept and handoff contrast are unpenalized.
        l2 = np.diag(np.r_[0, 0, np.ones(x.shape[1] - 2)])
        w = np.vstack([np.ones(m), weights])
        op = np.linalg.pinv(np.tensordot(w, a, axes=1) + l2, hermitian=True)
        coef = np.einsum("ik,ikd->id", op[:, 0], np.tensordot(w, b, axes=1))
        lo, hi = np.quantile(coef[1:], [0.025, 0.975], axis=0)
        for k, (key, value) in enumerate(y.items()):
            rows.append(
                dict(
                    task="contrast",
                    scope=name,
                    outcome=key,
                    n=mask.sum(),
                    series=m,
                    alternate=(mask & hand).sum(),
                    overlap=(mask & overlap).sum(),
                    alt_hits=value[mask & hand].sum(),
                    over_hits=value[mask & overlap].sum(),
                    gain=coef[0, k],
                    low=lo[k],
                    high=hi[k],
                )
            )
    for label, mask in dict(
        all=overlap | hand,
        both=overlap & zopen,
        alternate=hand & zopen,
        neither=hand & ~zopen,
        only_victim=overlap & ~zopen,
        pre=z["masks"]["available"],
        fresh=~z["masks"]["available"],
        new=zopen & ~prior,
        retained=zopen & prior,
        withdraw=~zopen & prior,
        hidden=~zopen & ~prior,
    ).items():
        if not mask.any():
            continue
        rows.append(
            dict(
                task="profile",
                scope=label,
                n=mask.sum(),
                fire=z["weapon"][mask].sum(),
                ready=z["masks"]["available"][mask].sum(),
                quiet=z["masks"]["quiet"][mask].sum(),
                view=z["view16"][mask].sum(),
                turn=(z["turn"][mask] * 90).mean(),
                movement=(z["delta"][mask] * 60).mean(),
                **{key: x[mask].sum() for key, x in y.items()},
            )
        )
    print("handoff", (hand & zopen).sum(), "overlap", (overlap & zopen).sum(), flush=True)


def forecasts(d, z, y, x, rows):
    r = z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, b = np.unique(demo, return_index=True, return_inverse=True)
    plans = {key: list(partners(d, r[idx], 0, "both", key == "strict")) for key in ("teams", "strict")}
    label = np.column_stack(list(y.values())).astype(float)
    preds = {k: ridge(arr, label, r >= 0, b, plans, 12, True) for k, arr in x.items()}
    for split in plans:
        scope = dict(
            all=r >= 0,
            available=z["masks"]["available"],
            exposed=z["exposure"][:, 1],
            reassign=z["masks"]["actor_control"],
        )
        for key, mask in scope.items():
            ci = bootstrap(d, r[mask])
            pairs = [
                ("full", "motion"),
                ("full", "wrong"),
                ("full", "lag"),
                ("full", "line"),
                ("history", "full"),
                ("motion", "frozen"),
            ]
            if key != "all":
                pairs = pairs[:2]
            for new, ref in pairs:
                a = preds[new][split].clip(0, 1)
                old = preds[ref][split].clip(0, 1)
                for j, target in enumerate(y):
                    if target not in ("both", "safe", "help", "cost", "win", "clean"):
                        continue
                    l = ((label[:, j] - a[:, j]) ** 2)[mask]
                    previous = ((label[:, j] - old[:, j]) ** 2)[mask]
                    rows.append(
                        dict(
                            task="forecast",
                            outcome=target,
                            scope=key,
                            split=split,
                            n=mask.sum(),
                            model=new,
                            ref=ref,
                            loss=l.mean(),
                            **ci(previous - l),
                        )
                    )
    return preds["full"]["teams"].clip(0, 1)


def activation(d, z, y, p, rows):
    # Difference in changes across equal-length bins. The injury
    # tick is deliberately left out of these firing diagnostics.
    r = z["r"]
    pre = z["masks"]["available"]
    after = z["shot1"][:, 2]
    before = z["shot0"][:, 2]
    prior = z["shot_prev"][:, 2]
    exposed = z["exposure"][:, 1]
    hand = z["shield"]
    q = z["masks"]["quiet"]
    hp = z["x"][np.arange(len(r)), z["w"][16], z["j"], 5]
    for label, mask in dict(
        screen=pre,
        hidden=~pre,
        quiet_screen=q & pre,
        retained=pre & z["view16"],
        lost=pre & ~z["view16"],
        gained=~pre & z["view16"],
        hidden_both=~pre & ~z["view16"],
        alternate=hand & exposed,
        overlap=~hand & exposed,
    ).items():
        ci = bootstrap(d, r[mask])
        # Aim approach is the change in exp(-degrees/18).
        for key, start, end in (
            ("before_fire", prior, before),
            ("fire", before, after),
            ("before_aim", z["aim_before"], z["oldaim"]),
            ("aim", z["oldaim"], z["aim"]),
            ("turn", 90 * z["gun0"] * 16 / 15, 90 * z["turn"] * 16 / 17),
            ("travel", 60 * z["speed_before"] * 16 / 15, 60 * z["delta"] * 16 / 17),
        ):
            if key == "before_fire" and label == "quiet_screen":
                continue
            rows.append(
                dict(
                    task="response",
                    scope=label,
                    outcome=key,
                    n=mask.sum(),
                    earlier=start[mask].mean(),
                    later=end[mask].mean(),
                    **ci((end.astype(float) - start)[mask]),
                )
            )
    # First qualifying checkpoint per round. Score support and cost
    # even if another player engages first.
    for key, target in (("help", 0), ("cost", 1)):
        score = p[:, list(y).index(key)]
        for cut in (0.10, 0.25, 0.40, 0.55):
            eligible = np.flatnonzero(score >= cut)
            ix = eligible[np.unique(r[eligible], return_index=True)[1]]
            if len(ix) < 10:
                continue
            good = ix[y[key][ix]]
            lag = z["damage"][good, target] - 16
            rows.append(
                dict(
                    task="call",
                    scope="teams",
                    outcome=key,
                    cut=cut,
                    n=len(ix),
                    hits=len(good),
                    miss=len(ix) - len(good),
                    observed=y[key][ix].mean(),
                    estimate=score[ix].mean(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    delayed=(lag >= 32).sum(),
                    protected=y["both"][good].sum(),
                    **bootstrap(d, r[ix])((y[key] - score)[ix]),
                )
            )
    for label, mask in dict(
        alternate=hand & exposed & y["help"] & y["both"] & z["shift"] & z["own"],
        cost=hand & exposed & y["cost"] & ~y["helper"],
        overlap=~hand & exposed & y["safe"],
        late=pre & y["clean"] & (z["damage"][:, 0] >= 48),
    ).items():
        if not mask.any():
            continue
        k = np.flatnonzero(mask)[0]
        meta = d.iloc[r[k]]
        print(
            label,
            meta["map"],
            "round",
            meta["round"],
            "tick",
            z["tick"][k],
            "victim/helper/rival",
            *(z[j][k] + 1 for j in ["j", "helper", "i"]),
            "preview",
            pre[k],
            "fire",
            after[k],
            "hp",
            hp[k],
            "help/cost/repeat",
            z["damage"][k, :3],
            "death rival/victim/friend",
            z["death"][k],
            "won",
            y["win"][k],
            flush=True,
        )


def peers(d, z, rows):
    # Same event, another friend without the initial possible screen.
    # Restrict to friends still at the checkpoint. Do not use later
    # helper responses or outcomes to select controls.
    x = z["x"]
    w = z["w"]
    r = z["r"]
    u = np.arange(len(r))
    h = z["helper"]
    j = z["j"]
    i = z["i"]
    team = j[:, None] // 5 * 5 + np.arange(5)
    old = x[:, w[-1]]
    visible = z["bank"][-1]["view"]
    eligible = (team != j[:, None]) & ~visible & (x[u[:, None], w[16], team, 5] > 0)
    angle = z["bank"][-1]["aim"]

    def dist(slot):
        return np.linalg.norm(old[u[:, None], team, :3] - old[u, slot, None, :3], axis=2)

    speed = np.linalg.norm(x[u[:, None], w[-16], team, :2] - old[u[:, None], team, :2], axis=2)

    def gap(arr):
        return np.abs(arr - arr[u, h % 5, None])

    range_gap = gap(dist(i))
    angle_gap = gap(angle)
    speed_gap = gap(speed)
    valid = z["masks"]["available"] & eligible.any(1)
    score = range_gap / 400 + angle_gap / 30 + speed_gap / 30 + gap(dist(j)) / 500
    key = np.where(eligible, score, np.inf).argmin(1)
    alt = team[u, key]
    matched = (range_gap[u, key] <= 400) & (angle_gap[u, key] <= 30) & (speed_gap[u, key] <= 30)
    firing = np.zeros((len(r), 3), bool)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    for q in np.flatnonzero(valid):
        a, b = np.searchsorted(raw[:, 0], [r[q], r[q] + 1])
        _, tick, src, _, gun, kind, _ = raw[a:b].T
        dt = tick - z["tick"][q]
        fire = (kind == 2) & (gun == 1) & (src == alt[q])
        firing[q] = [(fire & (dt >= m) & (dt < m + 16)).any() for m in (-32, -16, 1)]
    actual = np.column_stack([z[k][:, 2] for k in ("shot_prev", "shot0", "shot1")])

    def changes(slot):
        prior = x[u, w[-16], slot]
        current = old[u, slot]
        end = x[u, w[16], slot]

        def turn(a, b):
            return np.abs((a[:, 3] - b[:, 3] + 180) % 360 - 180)

        turn_change = turn(end, current) - turn(current, prior)

        def length(a, b):
            return np.linalg.norm(a[:, :2] - b[:, :2], axis=1)

        # -16 to -1 spans 15 ticks and -1 to +16 spans 17.
        travel = length(end, current) * 16 / 17 - length(current, prior) * 16 / 15
        earlier = x[u, w[-32], slot]
        trend = length(current, prior) * 16 / 15 - length(prior, earlier)
        return turn_change, travel, trend

    t1, m1, b1 = changes(h)
    t2, m2, b2 = changes(alt)
    a, b = [np.diff(arr.astype(float), axis=1) for arr in (actual, firing)]
    for label, mask in dict(
        other=valid, similar=valid & matched, tight=valid & matched & (speed_gap[u, key] <= 10)
    ).items():
        if mask.sum() < 10:
            continue
        ci = bootstrap(d, r[mask])
        for target, left, right in [
            ("pre", a[:, 0], b[:, 0]),
            ("after", a[:, 1], b[:, 1]),
            ("acceleration", a[:, 1] - a[:, 0], b[:, 1] - b[:, 0]),
            ("turn", t1, t2),
            ("travel", m1, m2),
            ("travel_pre", b1, b2),
            ("brake", m1 - b1, m2 - b2),
        ]:
            rows.append(
                dict(
                    task="peer",
                    scope=label,
                    outcome=target,
                    n=mask.sum(),
                    earlier=left[mask].mean(),
                    later=right[mask].mean(),
                    **ci((left - right)[mask]),
                )
            )


def main():
    d = development()[0]
    z = cohort(d)
    take = screens(d, z)
    for key in list(z):
        if key == "w":
            continue
        if key == "bank":
            z[key] = {dt: {k: v[take] for k, v in block.items()} for dt, block in z[key].items()}
        elif key == "frozen":
            z[key] = {k: v[take] for k, v in z[key].items()}
        else:
            z[key] = z[key][take]
    y = events(d, z)
    x = design(d, z)
    rows = []
    peers(d, z, rows)
    associations(d, z, y, rows)
    p = forecasts(d, z, y, x, rows)
    activation(d, z, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "onyxview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
