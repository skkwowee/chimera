"""Lazulite. At +32 after a fresh injury, is the next lead sustained?

Salal development injuries. Choose wounded-side nearest live teammate to
the wound location using surviving teammates at the pause. Require an
ongoing round, both sides alive, and the recorded and reconstructed roster
to agree then. Death of the original recipient does not remove a row.
Clocks overlap. First alerts deduplicate by round and tie-break by score.

Primary: held MSE for net players gained over the next five seconds,
positive for more enemy than friendly deaths. Compare both with bearing:
turns relative to an anonymous gun pulse by the nearest helper and other
teammates versus their initial alignment plus current public roster,
friendly HP, movements, turning magnitude, timing, geometry and recent
screen estimates. No unseen rival identity or location as predictors.
Reports are approximate emission opportunities within 2000u for guns
and 1100u for steps. Discard a listener's bin if a friendly pulse of
the same type excluding self is present. A potential report in ticks
-7..0 relative to impact is represented by a mean azimuth in 30 degree
sectors relative to orientation at impact. No proof of actual hearing,
intent, tactical communication or causal efficacy.

Every label begins AFTER the pause. Hold means net future manpower gain
is positive at +3 seconds and stays positive for the remaining two
seconds through +5 or terminal state. Clean adds no deaths in ticks 1..63
and no friendly death through +5. Recover means tied or behind now and
ahead at +5. Helper means dealing gun HP to a source of the helper's
estimated gun pulse within +5. Win is wounded side round victory.
Secure tests actual positive live-count advantage throughout +3..5,
including the starting count. Escape requires that the recipient is
alive at the pause and still alive five seconds later. Net and HP
refer to changes, respectively in players and gun HP in hundreds.
All horizons stop at round end. Short rounds retain the terminal tally.

Meet means an untied first gun HP exchange in the next five seconds
between this helper and the original shooter, regardless of a reported
pulse. Same and exposed count dealing or receiving gun HP from that
opponent. Give and take require striking first and intact adds survival
to give. Late_meet, delayed and protect respectively require meet, same,
or same with survival and no helper gunfire or opponent gun HP exchange
in either direction involving the helper in ticks 1..63. Other fighting
can continue. Conversion combines same and hold. Source IDs appear only
in outcomes or retrospective audit subsets. No opposing identity, opponent
pose, damage dealt indicator or future action is an input.

Bearing has reported direction at impact plus current signed relative
location, sight estimates through +16, own and friendly shot, step and
injury flags, equipment, movement and turn magnitude. Both adds the
half-second turn relative to the gun direction. Prior uses the earlier
half-second, mirror reverses the turn, wrong cycles the rotations across
living helpers where possible. Foot adds the same estimate for steps.
Joint adds how many other helpers face the same or different directions
while closing. Trace uses interim alignments every eighth second. No
guarantee that a relative bearing stays fixed while actors move.

An alignment has cosine above .7. Rule selects first new alignment per
round and closest pair at ties. Pre, flip and peer use older, opposite
and other available turns respectively. Quiet requires no helper shot or
gun HP loss since impact and no possible screen contact sampled at
impact, +8 or +16, permitting later contact before the +32 pause.
Rule gain is actual rate minus held bearing prediction. First rows
use fixed score thresholds with earliest clock and highest score on ties,
and median seconds on hits to exchange, first death or helper damage.
Other gains are paired squared error reductions except residual rows.
Given_exchange is conditional on the realized meet label. Joint scope
mixes those conditional models with a no-meet branch and scores all
opportunities, fitting conditional models in training only. Live_source,
linked and ongoing are diagnostic subsets with a living shooter, original
shooter in the helper's range report, or quiet helper and living shooter
respectively. Strict excludes teams, event and map. Teams allows the map,
maps excludes only map. Series resampling holds forecasts fixed. Secondary
analyses are exploratory with no multiple-testing adjustment.
"""

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from camelliaview16 import first
from cedarview16 import events
from dahliaview16 import forecast, norm
from foxgloveview16 import matrix
from history16 import OUT, development
from refugegrid16 import read
from rotateroute16 import bootstrap


def assemble(d):
    z = read()
    raw, fall, _, _ = events(d, z)
    with np.load(OUT / "salalbank-local.npz") as f:
        e = f["e"]
        dt = f["dt"]
        j = f["j"]
        order = f["order"]
        r = f["r"]
        signal = f["signal"][:, :5]
        sight = f["geom"][:, :, :5, 5:, 3].any(3)
    age = 32
    idx = np.arange(len(r))
    pos = z["x"][e, z["off"].searchsorted(age)][idx[:, None], order]
    live = dt > age
    ally = (np.arange(5) != j[:, None] % 5) & live[:, :5]
    ok = (live == (pos[:, :, 5] > 0)).all(1)
    keep = ok & ally.any(1) & live[:, 5:].any(1) & (z["remaining"][e] > age)
    print("Salal, roster mismatch on active, retained", len(e), ((~ok) & (z["remaining"][e] > age)).sum(), keep.sum())
    e, r, order, j, dt, signal, sight, ally, live = [k[keep] for k in (e, r, order, j, dt, signal, sight, ally, live)]
    n = len(e)
    idx = np.arange(n)
    x = z["x"][e, :10]
    assert np.array_equal(z["off"][:10], [-64, -32, -16, -8, -1, 0, 8, 16, 24, 32])
    x = x.transpose(0, 2, 1, 3)[idx[:, None], order]
    origin = x[idx, j % 5, 4, :3]
    dist = norm(x[:, :5, 5, :3] - origin[:, None])
    h = np.where(ally, dist, np.inf).argmin(1)
    t = dict(
        r=r,
        j=j,
        shooter_live=live[idx, 5 + z["i"][e] % 5],
        clock=z["tick"][e] + 32,
        seconds=(z["tick"][e] + 32 - z["start"][e]) / 64,
        order=order,
        live=live,
        dt=dt - 32,
        ally=ally,
        h=h,
        sight=sight,
        signal=signal,
        dist=dist,
        was=x[:, :5, 5],
        now=x[:, :5, 9],
        old=x[:, :5, 1],
        track=x[:, :5, 6:10, 3],
        present=live[idx, j % 5],
        fatal=dt[idx, j % 5] == 0,
        origin=origin,
        count=live[:, :5].sum(1) - live[:, 5:].sum(1),
        dmg=z["dmg"][e],
    )
    np.testing.assert_array_equal(fall[r[:, None], order] - t["clock"][:, None], t["dt"])
    activity = np.zeros((n, 5, 4), bool)
    az = np.zeros((n, 5, 2, 2))
    emit = np.zeros((n, 5, 10), bool)
    later = np.full(n, 9999)
    hit = np.full(n, 9999)
    any_hp = np.zeros(n)
    duel = np.full((n, 4), 9999)
    on_source = np.zeros(n, bool)
    # Look up each event relative to injury. Only the up-to-pause
    # branch has access to input arrays.
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    for a, (start, stop) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, weapon, kind, damage = raw[start:stop].T
        lag = tick - t["clock"][a]
        fire = (kind == 2) & (weapon == 1) & (src >= 0)
        step = (kind == 3) & (src >= 0)
        hp = (kind == 0) & (weapon == 1) & (damage > 0) & (dst >= 0) & (src >= 0) & (src // 5 != dst // 5)
        friendly = src // 5 == j[a] // 5
        recent = (lag > -32) & (lag <= 0)
        for u, (flag, who) in enumerate(((fire, src), (step, src), (hp, src), (hp, dst))):
            m = recent & flag & (who // 5 == j[a] // 5)
            activity[a, who[m] % 5, u] = True
        bin_ = (lag >= -39) & (lag <= -32) & (fire | step)
        if bin_.any():
            when = lag[bin_] + 32
            piece = z["off"].searchsorted(when)
            alpha = ((when - z["off"][piece - 1]) / (z["off"][piece] - z["off"][piece - 1]))[:, None, None]
            pos = (
                x[a][:, piece - 1, :3].transpose(1, 0, 2) * (1 - alpha) + x[a][:, piece, :3].transpose(1, 0, 2) * alpha
            )
            original = src[bin_]
            slot = (original - 5 * (j[a] // 5)) % 10
            vec = pos[np.arange(len(slot)), slot, None] - pos[:, :5]
            radius = np.where(fire[bin_], 2000, 1100)
            valid = (norm(vec) <= radius[:, None]) & (slot[:, None] != np.arange(5))
            for u in range(2):
                keep = valid & (fire[bin_, None] == u)
                ok = keep & ~(keep & (slot[:, None] < 5)).any(0)
                np.testing.assert_array_equal(ok.any(0), signal[a, :, 3, 4 + u])
                az[a, :, u] = (vec[:, :, :2] / norm(vec[:, :, :2]).clip(min=0.01)[:, :, None] * ok[:, :, None]).sum(0)
                if u == 1:
                    b, c = np.where(ok)
                    emit[a, c, original[b]] = True
        future = hp & (lag > 0) & (lag <= 320)
        any_hp[a] = (damage[future] * np.where(friendly[future], 1, -1)).sum() / 100
        b = future & (src == order[a, h[a]])
        hit[a] = lag[b].min(initial=9999)
        later[a] = lag[b & emit[a, h[a], dst]].min(initial=9999)
        # Outcome linkage independent of the pulse range or scope.
        target = z["i"][e[a]]
        on_source[a] = emit[a, h[a], target]
        received = future & (dst == order[a, h[a]])
        trigger = fire & (lag > 0) & (src == order[a, h[a]])
        for u, m in enumerate((b & (dst == target), received & (src == target), received, trigger)):
            duel[a, u] = lag[m].min(initial=9999)
    # Convert the audio front end to a coarse heading, then discard
    # identities and absolute emission coordinates.
    bearing = np.rad2deg(np.arctan2(az[:, :, :, 1], az[:, :, :, 0]))
    t.update(
        active=activity,
        sector=wrap(30 * np.rint(wrap(bearing - t["was"][:, :, 3, None]) / 30)),
        heard=norm(az) > 0,
        help_time=later,
        hp=any_hp,
        hit=hit,
        duel=duel,
        on_source=on_source,
    )
    return t


def outcomes(d, t):
    dt = t["dt"]
    own = np.where(dt[:, :5] > 0, dt[:, :5], 10**8)
    enemy = np.where(dt[:, 5:] > 0, dt[:, 5:], 10**8)
    first = np.minimum(own.min(1), enemy.min(1))
    net = (enemy <= 320).sum(1) - (own <= 320).sum(1)
    # Check +3s, then each friendly death through +5. Same tick
    # changes settle jointly, and only friendly deaths can erase a lead.
    check = np.c_[np.full(len(dt), 192), own.clip(192, 320)]
    advantage = (enemy[:, None, :] <= check[:, :, None]).sum(2) - (own[:, None, :] <= check[:, :, None]).sum(2)
    hold = advantage.min(1) > 0
    assert not (hold & (net <= 0)).any()
    t.update(lead=first, net=net)
    give, take, incoming, fire = t["duel"].T
    h = t["h"]
    alive = own[np.arange(len(h)), h] > 320
    lead = np.minimum(give, take)
    meet = (lead <= 320) & (give != take)
    earlier = np.minimum.reduce([incoming, t["hit"], fire]) < 64
    t.update(exchange=lead, early=earlier, alive=alive)
    secure = (advantage.min(1) + t["count"]) > 0
    escape = t["present"] & (dt[np.arange(len(dt)), t["j"] % 5] > 320)
    return dict(
        secure=secure,
        escape=escape,
        late_meet=meet & ~earlier,
        meet=meet,
        same=give <= 320,
        exposed=take <= 320,
        give=meet & (give < take),
        take=meet & (take < give),
        intact=meet & (give < take) & alive,
        delayed=(give <= 320) & ~earlier,
        protect=(give <= 320) & ~earlier & alive,
        conversion=(give <= 320) & hold,
        hold=hold,
        clean=hold & (first >= 64) & (own.min(1) > 320),
        recover=(t["count"] <= 0) & (t["count"] + net > 0),
        gain=net > 0,
        loss=net < 0,
        helper=t["help_time"] <= 320,
        anyhit=t["hit"] <= 320,
        survive=own.min(1) > 320,
        win=d.win.to_numpy()[t["r"]] == (t["j"] < 5),
    )


def design(t):
    h = t["h"]
    n = len(h)
    idx = np.arange(n)
    live = t["live"][:, :5]
    peer = t["ally"].copy()
    peer[idx, h] = False
    v = t["j"] % 5
    now, was, old = t["now"], t["was"], t["old"]
    sig = t["signal"]
    sight = t["sight"]
    active = t["active"]

    def team(a, mask=live):
        return (a * mask).sum(1)

    def pool(a):
        return np.c_[a[idx, h], (a * peer[:, :, None]).sum(1) / 3]

    def profile(p):
        return np.stack(
            [
                p[:, :, 5] / 100,
                p[:, :, 6] / 100,
                p[:, :, 7] / 5000,
                (p[:, :, 8] > 0) & (p[:, :, 9] == 0),
                p[:, :, 10],
                p[:, :, 14] > 0,
            ],
            2,
        )

    q = profile(now) * live[:, :, None]
    roster = np.c_[
        np.ones(n),
        t["seconds"] / 100,
        t["j"] < 5,
        t["count"],
        live.sum(1),
        t["count"] > 0,
        t["count"] < 0,
        t["count"] == 0,
        t["live"][:, 5:].sum(1) == 1,
        t["present"],
        t["fatal"],
        t["dmg"] / 100,
        was[idx, v, 5] / 100,
        ((t["dt"] >= -32) & (t["dt"] <= 0))[:, :5].sum(1),
        ((t["dt"] >= -32) & (t["dt"] <= 0))[:, 5:].sum(1),
        q.sum(1) / 4,
        q[idx, v],
        pool(q),
    ]
    signals = np.concatenate(
        [
            active[:, :, [0, 1, 3]],
            sig[:, :, :3, :4][:, :, :, [0, 1, 3]].sum(2) / 3,
            sig[:, :, 3, :4][:, :, [0, 1, 3]],
            sight[:, :3].any(1)[:, :, None],
            sight[:, 3:].any(1)[:, :, None],
        ],
        2,
    )
    action = np.c_[pool(signals), signals[idx, v]]
    relative = t["origin"][:, None] - now[:, :, :3]
    offset = np.degrees(np.arctan2(relative[:, :, 1], relative[:, :, 0])) - now[:, :, 3]
    gap = norm(relative)
    geometry = pool(
        np.stack(
            [
                np.exp(-gap / 650),
                np.exp(-t["dist"] / 650),
                cosine(offset),
                cosine(now[:, :, 3] - now[idx, h, 3, None]),
                np.exp(-norm(now[:, :, :3] - now[idx, h, None, :3]) / 650),
            ],
            2,
        )
    )

    def movement(a, b):
        diff = wrap(b[:, :, 3] - a[:, :, 3])
        speed = norm(b[:, :, :3] - a[:, :, :3])
        return pool(np.stack([cosine(diff), abs(diff) >= 15, speed / 125, speed < 15], 2))

    path = movement(was, now)
    past = movement(old, was)
    reports = pool(np.concatenate([sig[:, :, :3, 4:].sum(2) / 3, t["heard"], sig[:, :, 4:, 4:].sum(2) / 2], 2))
    delta = wrap(now[:, :, 3] - was[:, :, 3])
    prior = wrap(was[:, :, 3] - old[:, :, 3])
    sector = t["sector"]
    heard = t["heard"]

    def wave(a, u):
        return pool(np.stack([a, a > 0.7], 2) * heard[:, :, u, None])

    def facing(u):
        return wave(cosine(sector[:, :, u]), u)

    def change(u, d):
        initial = cosine(sector[:, :, u])
        latest = cosine(sector[:, :, u] - d)
        values = np.stack([latest - initial, (latest > 0.7) & (initial <= 0.7), (latest <= 0.7) & (initial > 0.7)], 2)
        return pool(values * heard[:, :, u, None])

    # Derange actions only across live teammates, leave a lone helper
    # in place. Event assignment and nominal bearing remain unchanged.
    order = np.arange(5)
    opt = (order[:, None] + np.arange(1, 6)) % 5
    nxt = opt[order[None, :], t["ally"][:, opt].argmax(2)]
    alt = delta[idx[:, None], nxt]
    heard_gun = heard[:, :, 1]
    after = cosine(sector[:, :, 1] - delta) > 0.7
    initial = cosine(sector[:, :, 1]) > 0.7
    closing = (norm(relative) < t["dist"] - 50) & t["ally"]
    t.update(
        pre_reach=cosine(sector[idx, h, 1] - prior[idx, h]) > 0.7,
        peer_reach=cosine(sector[idx, h, 1] - alt[idx, h]) > 0.7,
        flip_reach=cosine(sector[idx, h, 1] + delta[idx, h]) > 0.7,
        gun=heard_gun[idx, h],
        step=heard[idx, h, 0],
        aligned=initial[idx, h],
        after=after[idx, h],
        turn=delta[idx, h],
        bearing=sector[idx, h, 1],
        shared=team(heard_gun & after, t["ally"]) >= 2,
        close=closing[idx, h],
        quiet=~(active[idx, h, 0] | active[idx, h, 3] | sight[idx, 3:, h].any(1)),
        vision=sight[idx, 3:, h].any(1),
    )
    # Ally spacing and whether another helper points into the same sector.
    world = was[:, :, 3] + sector[:, :, 1]

    def cross(phase):
        yaw = was[:, :, 3] + phase
        common = cosine(yaw - world[idx, h, None]) > 0.7
        separate = cosine(yaw - yaw[idx, h, None]) < 0.7
        other = heard_gun & (cosine(yaw - world) > 0.7)
        own = other[idx, h]
        return np.c_[
            team(common, peer) * heard_gun[idx, h],
            team(other, peer) * own,
            team(other & separate, peer) * own,
            team(heard_gun & ~other, peer) * own,
            own * closing[idx, h],
            team(other & closing, peer),
        ]

    def track(idx):
        turns = wrap(t["track"] - was[:, :, 3, None])
        phase = turns if idx is None else turns[np.arange(n)[:, None], idx]
        aligned = (cosine(sector[:, :, 1, None] - phase) > 0.7) & heard_gun[:, :, None]
        return pool(np.stack([aligned[:, :, 0], aligned[:, :, 1], aligned[:, :, 2], aligned.all(2)], 2))

    blocks = dict(
        trace=track(None),
        swap=track(nxt),
        roster=roster,
        action=action,
        geo=geometry,
        past=past,
        path=path,
        reports=reports,
        gun=facing(1),
        step=facing(0),
        rotate=change(1, delta),
        prior=change(1, prior),
        wrong=change(1, alt),
        mirror=change(1, -delta),
        foot=change(0, delta),
        pair=cross(delta),
        prepair=cross(prior),
        static=cross(np.zeros_like(delta)),
        mispaired=cross(alt),
    )
    common = "roster action geo past path"
    ref = common + " reports step gun"
    full = ref + " rotate"
    forms = dict(
        roster="roster",
        motion=common,
        pulses=common + " reports",
        bearing=ref,
        both=full,
        prior=ref + " prior",
        wrong=ref + " wrong",
        mirror=ref + " mirror",
        trace=full + " trace",
        swap=full + " swap",
        foot=full + " foot",
        joint=full + " pair",
        old_joint=full + " prepair",
        static=full + " static",
        mispaired=full + " mispaired",
    )
    x, f = matrix(blocks, forms)
    x[:, 1:] /= 2
    return x, f


def describe(d, t, y, rows):
    latest = t["gun"]
    new = latest & t["after"] & ~t["aligned"]
    holding = latest & t["after"] & t["aligned"]
    groups = dict(
        all=latest | ~latest,
        absent=~latest,
        heard=latest,
        new=new,
        hold=holding,
        off=latest & t["aligned"] & ~t["after"],
        away=latest & ~t["aligned"] & ~t["after"],
        pair=latest & t["after"] & t["shared"],
        single=latest & t["after"] & ~t["shared"],
        forward=latest & t["after"] & t["close"],
        no_close=latest & t["after"] & ~t["close"],
    )
    for scope, mask in dict(all=t["r"] >= 0, wounded=t["present"], lost=~t["present"], quiet=t["quiet"]).items():
        for name, flag in groups.items():
            a = mask & flag
            if a.sum() < 20:
                continue
            rows.append(
                dict(
                    same=y["same"][a].sum(),
                    exposed=y["exposed"][a].sum(),
                    meet=y["meet"][a].sum(),
                    give=y["give"][a].sum(),
                    protect=y["protect"][a].sum(),
                    intact=y["intact"][a].sum(),
                    split="observed",
                    scope=scope,
                    model=name,
                    n=a.sum(),
                    net=t["net"][a].mean(),
                    hp=t["hp"][a].mean(),
                    holds=y["hold"][a].sum(),
                    clean=y["clean"][a].sum(),
                    helped=y["helper"][a].sum(),
                    loss_count=y["loss"][a].sum(),
                    won=y["win"][a].sum(),
                )
            )


def evaluate(d, t, y, p, split, rows):
    r = t["r"]
    for scope, a in dict(
        all=r >= 0,
        wounded=t["present"],
        lost=~t["present"],
        quiet=t["quiet"] & t["gun"],
        several=(t["ally"].sum(1) > 1) & t["gun"],
    ).items():
        if split != "strict" and scope != "all":
            continue
        ci = bootstrap(d, r[a])
        for label, truth in y.items():
            if scope != "all" and label not in ("net", "same", "meet", "intact", "late_meet", "secure", "escape"):
                continue
            if scope == "lost" and label == "escape":
                continue
            scale = dict(net=10, hp=20).get(label, 1)
            loss = {name: ((v[label][a] - truth[a]) * scale) ** 2 for name, v in p.items()}
            for name, v in p.items():
                if (
                    scope != "all"
                    or split != "strict"
                    or label not in ("net", "hold", "meet", "same", "exposed", "win")
                ) and name not in ("motion", "both", "bearing"):
                    continue
                ref = (
                    "bearing" if name == "both" else "joint" if name in ("mispaired", "old_joint", "static") else "both"
                )
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        reference=ref,
                        label=label,
                        n=a.sum(),
                        rate=(truth[a].mean() - (0.5 if scale > 1 else 0)) * scale,
                        pred=(v[label][a].mean() - (0.5 if scale > 1 else 0)) * scale,
                        loss=loss[name].mean(),
                        **ci(loss[ref] - loss[name]),
                    )
                )
    if split == "strict":
        idx = np.arange(len(r))
        for rule in ("after", "pre_reach", "peer_reach", "flip_reach"):
            for quiet in (False, True):
                source = t["gun"] & ~t["aligned"] & t[rule] & ((t["ally"].sum(1) > 1) if rule == "peer_reach" else True)
                if quiet:
                    source &= t["quiet"]
                a = first(r, t["clock"], -t["dist"][idx, t["h"]], source)
                if len(a) < 25:
                    continue
                success = a[y["meet"][a]]
                ci = bootstrap(d, r[a])
                for label in ("meet", "give", "intact", "late_meet", "net", "hold", "secure", "win"):
                    scale = 10 if label == "net" else 1
                    ref = p["bearing"][label][a]
                    v = y[label][a]
                    rows.append(
                        dict(
                            split=split,
                            scope="quiet_rule" if quiet else "rule",
                            model=rule,
                            label=label,
                            reference="bearing",
                            n=len(a),
                            hits=v.sum() if scale == 1 else np.nan,
                            rate=(v.mean() - (0.5 if scale > 1 else 0)) * scale,
                            pred=(ref.mean() - (0.5 if scale > 1 else 0)) * scale,
                            median=np.median(t["exchange"][success]) / 64,
                            **ci((v - ref) * scale),
                        )
                    )
                if quiet and rule == "after":
                    for criterion in (y["protect"] & y["win"], y["take"] & ~y["win"], ~y["meet"]):
                        subset = a[criterion[a]]
                        if not len(subset):
                            continue
                        k = subset[p["both"]["meet"][subset].argmax()]
                        z = d.iloc[r[k]]
                        print(
                            "new rule",
                            z.demo,
                            z["round"],
                            t["seconds"][k],
                            t["j"][k] + 1,
                            t["order"][k, t["h"][k]] + 1,
                            "q",
                            p["both"]["meet"][k],
                            "pose",
                            t["bearing"][k],
                            t["turn"][k],
                            "time",
                            t["duel"][k],
                            "net",
                            t["net"][k],
                            "lead",
                            t["lead"][k],
                            "hold",
                            y["hold"][k],
                            "win",
                            y["win"][k],
                        )
        # Retrospective audits only: an identifiable live shooter or
        # one among the anonymous emitters. Restrictions are not alerts.
        for part, mask in dict(
            live_source=t["shooter_live"], linked=t["on_source"], ongoing=t["gun"] & t["shooter_live"] & t["quiet"]
        ).items():
            ci = bootstrap(d, r[mask])
            for label in ("meet", "give", "intact", "late_meet", "net", "hold"):
                scale = 10 if label == "net" else 1
                base = ((p["bearing"][label][mask] - y[label][mask]) * scale) ** 2
                own = ((p["both"][label][mask] - y[label][mask]) * scale) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=part,
                        model="both",
                        label=label,
                        reference="bearing",
                        n=mask.sum(),
                        loss=own.mean(),
                        **ci(base - own),
                    )
                )
    for model in ("motion", "both"):
        for label, cuts in dict(
            clean=(0.15, 0.25),
            hold=(0.25, 0.35),
            helper=(0.2, 0.3),
            same=(0.2, 0.35, 0.5),
            delayed=(0.08, 0.12),
            protect=(0.05, 0.1),
            meet=(0.3, 0.5),
        ).items():
            if model == "motion" and split != "strict":
                continue
            for cut in cuts:
                q = p[model][label]
                a = first(r, t["clock"], q, q >= cut)
                if len(a) < 20:
                    continue
                ok = a[y[label][a]]
                lead = (
                    t["help_time"]
                    if label == "helper"
                    else t["lead"]
                    if label in ("hold", "clean")
                    else t["exchange"]
                    if label == "meet"
                    else t["duel"][:, 0]
                )
                v = bootstrap(d, r[a])(y[label][a].astype(float))
                rows.append(
                    dict(
                        split=split,
                        scope="first",
                        model=model,
                        label=label,
                        cut=cut,
                        n=len(a),
                        hits=len(ok),
                        rate=v["gain"],
                        pred=q[a].mean(),
                        low=v["low"],
                        high=v["high"],
                        median=np.median(lead[ok]) / 64 if len(ok) else np.nan,
                        won=y["win"][a].sum(),
                        helped=y["helper"][a].sum(),
                        net=t["net"][a].mean(),
                        clean=y["clean"][a].sum(),
                    )
                )
                if split == "strict" and model == "both" and label == "delayed" and cut == 0.08:
                    for flag in (y["protect"], y["exposed"] & ~y["same"]):
                        subset = a[flag[a] & t["gun"][a] & t["after"][a] & ~t["aligned"][a]]
                        if not len(subset):
                            continue
                        k = subset[q[subset].argmax()]
                        z = d.iloc[r[k]]
                        print(
                            "delayed",
                            z.demo,
                            z["round"],
                            t["seconds"][k],
                            "slots",
                            t["j"][k] + 1,
                            t["order"][k, t["h"][k]] + 1,
                            "q,angle,turn",
                            q[k],
                            t["bearing"][k],
                            t["turn"][k],
                            "times",
                            t["duel"][k],
                            "lead,net,won",
                            t["lead"][k],
                            t["net"][k],
                            y["win"][k],
                        )
                if split == "strict" and model == "both" and label == "clean" and cut == 0.15:
                    for flag in (y["clean"], y["loss"]):
                        ids = a[t["gun"][a] & t["after"][a] & ~t["aligned"][a] & flag[a]]
                        if not len(ids):
                            continue
                        k = ids[q[ids].argmax()]
                        z = d.iloc[r[k]]
                        print(
                            z.demo,
                            z["round"],
                            t["seconds"][k],
                            "slots",
                            t["j"][k] + 1,
                            t["order"][k, t["h"][k]] + 1,
                            "p",
                            q[k],
                            "sector,turn",
                            t["bearing"][k],
                            t["turn"][k],
                            "lead,net,won",
                            t["lead"][k],
                            t["net"][k],
                            y["win"][k],
                            t["dt"][k],
                        )


def conditions(d, t, x, f, y):
    from exactbridge16 import partners
    from varisciteview16 import ridge

    r = t["r"]
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(groups, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(arena != k, arena == k) for k in np.unique(arena)],
    )
    labels = np.c_[y["give"], y["net"], y["hold"], y["win"]]
    q = {}
    for model in ("bearing", "both", "prior", "wrong", "mirror"):
        q[model] = tuple(ridge(x[:, f[model]], labels, m, g, folds, 60, True) for m in (y["meet"], ~y["meet"]))
    return q


def decomposed(d, t, y, p, q, split, rows):
    r = t["r"]
    ci = bootstrap(d, r)
    rate = y["meet"]
    cf = bootstrap(d, r[rate])
    for col, label in enumerate(("give", "net", "hold", "win")):
        cond = {k: u[0][split][:, col].clip(0, 1) for k, u in q.items()}
        loss = {k: ((vals[rate] - y[label][rate]) * (10 if label == "net" else 1)) ** 2 for k, vals in cond.items()}
        for model in cond:
            reference = "bearing" if model == "both" else "both"
            rows.append(
                dict(
                    split=split,
                    scope="given_exchange",
                    label=label,
                    model=model,
                    reference=reference,
                    n=rate.sum(),
                    loss=loss[model].mean(),
                    **cf(loss[reference] - loss[model]),
                )
            )
            if model != "both":
                continue
            prob = p[model]["meet"]
            value = prob * cond[model] + (1 - prob) * q[model][1][split][:, col].clip(0, 1)
            factor = 10 if label == "net" else 1
            direct = ((p[model][label] - y[label]) * factor) ** 2
            err = ((value - y[label]) * factor) ** 2
            rows.append(
                dict(
                    split=split,
                    scope="joint",
                    label=label,
                    model="mixture",
                    reference="both",
                    n=len(r),
                    loss=err.mean(),
                    **ci(direct - err),
                )
            )
    if split != "strict":
        return
    for label in ("net", "meet", "give", "hold", "win"):
        factor = 10 if label == "net" else 1
        for group, mask in dict(
            new=t["gun"] & t["after"] & ~t["aligned"],
            held=t["gun"] & t["after"] & t["aligned"],
            split=t["gun"] & t["after"] & ~t["shared"],
            together=t["gun"] & t["after"] & t["shared"],
        ).items():
            truth = y[label][mask]
            base = p["bearing"][label][mask]
            rows.append(
                dict(
                    split=split,
                    scope="residual",
                    label=label,
                    model=group,
                    reference="bearing",
                    n=mask.sum(),
                    rate=(truth.mean() - (0.5 if label == "net" else 0)) * factor,
                    pred=(base.mean() - (0.5 if label == "net" else 0)) * factor,
                    **bootstrap(d, r[mask])((truth - base) * factor),
                )
            )


def main():
    d = development()[0]
    t = assemble(d)
    y = outcomes(d, t)
    x, f = design(t)
    print(
        "counts",
        len(t["r"]),
        np.unique(t["r"]).size,
        d.series.iloc[t["r"]].nunique(),
        {k: int(v.sum()) for k, v in y.items()},
    )
    rows = []
    describe(d, t, y, rows)
    y.update(net=0.5 + t["net"] / 10, hp=0.5 + t["hp"] / 20)
    q = conditions(d, t, x, f, y)
    for split, p in forecast(d, t, x, f, y):
        decomposed(d, t, y, p, q, split, rows)
        evaluate(d, t, y, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "lazuliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
