"""Rhodonite. Will the quiet CT's nearest teammate actually reply?

Every living preplant CT (j) and nearest living teammate (i) within
1200 units, both without HP loss, firearm discharge or sampled possible
opponent sight in the prior second. Directed clocks, ties by slot. Forecast
every such opportunity, never selecting on the next fight. Shared friendly
poses, status, step estimates, approximate gun reports, public counts and
map geometry only. Petalite view controls use map, smoke and flash proxies.
Anonymous 125ms step bins suppress in-range friendly overlaps. Sector
estimates use a single circular mean rounded to 45 degrees in each
occupied bin. No hidden identities, ranges or enemy positions in model
features. This assumes shared directional estimates, not proven perception.

Primary is held Brier gain for coordinated fire: do synchronized step bins
at the two players add value beyond individual activity, friendly spacing,
heading histories, ray proxies, weapon and opportunity? Strike requires
j dealing or taking the first gun HP of this pair within 1-8s after pause,
one opposing slot involved, no earlier damage by either and no discharge
or death of either before +1s. Coordinated fire requires i to discharge a gun
from impact through two seconds afterwards, including same tick and ongoing
bursts. First adds no earlier helper shot. Reply requires same-opponent gun
damage by i. Save adds survival of j through two seconds after the strike,
revenge occurs only after j dies. Solo is death by then without a reply.
Shortened rounds truncate all events and survival means no recorded death.
The opponent need not have emitted any estimated pulse. Initial direction
is a sensitivity model using reported radii, interpolated listener poses
and projected sectors at an assumed range of 750u. Full adds current
coincidences to the base half-second counts and controls. Shift rotates
helper bins by half a second. Old uses the preceding second, past earlier
poses. Conditional fits only see training strikes. Joint is held strike
risk times a conditional forecast (timed marginalizes over three timing
bins), issued on all clocks. Conditional rows alone are retrospective.

The separate impact test opens a new decision at the tick of an incoming
gun injury. It does not forecast the injury itself. See impact() for this
risk set. The original nearest ally must remain quiet through impact.
Reassign to the currently nearest quiet ally. Rerank rows contrast observed
outcomes for new versus previous ally at these same clocks. Other impact
models all target the newly selected player. Base retains earlier context
and victim state; assigned adds current helper geometry and equipment;
prior substitutes the previous helper, stale substitutes earlier poses,
motion adds recent motion and action adds victim movement, readiness and
firing cadence. Heard adds estimated bins of anonymous steps and shots
over the last second through impact, using fixed 1100/2000-unit radii with
friendly overlaps suppressed. Direction adds alignment to those bearings;
rewind keeps bearings but substitutes yaw half a second ago. Cutearly omits
the impact bin (ticks -7..0) for alignment, retaining all occupancy counts.
Gun and step ablations remove the other channel's direction only. The
secondary screen check adds anonymous potential visibility and visible
range/aim estimates over four samples (-32, -16, -8, 0), with no cue IDs.
It uses Salal cache coverage only, no calls are chosen on this subset.

Reaction rows select first alert per round after the injury. Fire is the
helper's first firearm discharge in +1..192 ticks; rapid restricts that
to ticks 1..31, second to ticks 64..192. Reply is same-rival gun HP in
1..192, rescue adds j still alive at 192. Lead is seconds to success.
First rows are instead first alerts at pre-injury pauses with lead to
strike, early to the earliest firearm discharge, HP or death of the pair.
Counts on alert rows describe all alerts including failures. Survival,
reply and firing are associations, no claim of intent or preventing death.
Thresholds and non-primary comparisons are exploratory. Strict ridge refits
omit both teams, event and map; teams retains the map, maps excludes
only the map. Paired series intervals keep predictions fixed.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from history16 import OUT, development
from petaliteview16 import build
from rotateroute16 import bootstrap
from sinhaliteview16 import events


def targets(d, t):
    key, tick, log = events(d)
    r, i, j = t["r"], t["i"], t["j"]
    shot = log[(log[:, 5] == 2) & (log[:, 4] == 1) & (log[:, 2] >= 5)]
    dead = log[(log[:, 5] == 1) & (log[:, 3] >= 5)]
    hp = log[
        (log[:, 5] == 0)
        & (log[:, 4] == 1)
        & (log[:, 6] > 0)
        & (log[:, 2] >= 0)
        & (log[:, 3] >= 0)
        & (log[:, 2] // 5 != log[:, 3] // 5)
    ]

    def lag(e, col, slot, start=1):
        a = e[:, col] if isinstance(col, int) else col
        idx = np.sort((e[:, 0] * 10 + a) * 1000000 + e[:, 1])
        now = (key[r] * 10 + slot) * 1000000 + tick[r]
        return (np.r_[idx, 10**15][np.searchsorted(idx, now + start)] - now).clip(max=99999)

    when = []
    for k in range(5):
        e = hp[(hp[:, 2] == k) | (hp[:, 3] == k)]
        when.append(lag(e, np.maximum(e[:, 2], e[:, 3]), j))
    when = np.column_stack(when)
    at = when.min(1)
    helper = lag(hp, np.maximum(hp[:, 2], hp[:, 3]), i)
    shooter = lag(shot, 2, j)
    covering = lag(shot, 2, i)
    death = lag(dead, 3, j)
    lost = lag(dead, 3, i)
    assert (at <= 99999).all()
    early = np.minimum.reduce([shooter, covering, death, lost, at, helper])
    strike = (early >= 64) & (at <= 512) & (at < helper) & ((when == at[:, None]).sum(1) == 1)
    answer = lag(shot, 2, i, at)
    reply = np.full(len(r), 99999)
    for k in range(5):
        mask = when[:, k] == at
        dt = lag(hp[hp[:, 3] == k], 2, i, at)
        reply[mask] = dt[mask]
    fire = strike & (answer <= at + 128)
    effective = strike & (reply <= at + 128)
    survive = strike & (death > at + 128)
    opening = fire & (covering >= at)
    solo = strike & ~survive & ~effective
    incident = lag(hp[hp[:, 3] >= 5], 3, j) == at
    t.update(
        at=at, earliest=early, answer=answer, reply=reply, death=death, win=d.win.to_numpy()[r] == 0, covering=covering
    )
    return dict(
        strike=strike,
        fire=fire,
        first=opening,
        reply=effective,
        save=effective & survive,
        revenge=effective & (reply > death),
        solo=solo,
        survive=survive,
        hit=strike & incident,
        unanswered=strike & ~fire,
        die_quiet=strike & ~fire & ~survive,
        defeat=strike & ~t["win"],
        win=t["win"],
    )


def directions(d, h, r, i, j):
    keys = np.unique(np.r_[10 * r + i, 10 * r + j])
    a, b = keys // 10, keys % 10
    lookup = np.full((len(d), 10), -1)
    lookup[a, b] = np.arange(len(keys))
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        tab = np.full_like(lookup, -1)
        tab[f["r"], f["j"]] = np.arange(len(f["r"]))
        assert (tab[a, b] >= 0).all()
        occ = f["bits"][tab[a, b]].reshape(-1, 16)
    raw = np.vstack(
        [np.load(OUT / "tideview_local" / f"{s}_{m}.npz")["rows"] for s, m in d.groupby(["series", "demo"]).indices]
    )
    raw = raw[(raw[:, 1] < 5) & np.isin(raw[:, 0], a)]
    vec = np.zeros((*occ.shape, 2))
    for slot in range(5, 10):
        sample = raw[lookup[raw[:, 0].astype(int), slot] >= 0]
        s, _, age = sample[:, :3].astype(int).T
        n = lookup[s, slot]
        ix = -1 - age // 32
        ratio = (age % 32)[:, None] / 32
        point = h[s, ix, slot, :3] * (1 - ratio) + h[s, ix - 1, slot, :3] * ratio
        offset = sample[:, 4:] - point
        ok = (norm(offset) <= sample[:, 3]) & occ[n, age // 8]
        unit = offset[:, :2] / norm(offset[:, :2]).clip(min=0.01)[:, None]
        np.add.at(vec, (n[ok], age[ok] // 8), unit[ok])
    assert ((norm(vec) > 1e-6) == occ).all()
    bearing = np.arctan2(vec[:, :, 1], vec[:, :, 0])
    heading = np.rint(bearing / (np.pi / 4)) * (np.pi / 4)
    unit = np.stack([np.cos(heading), np.sin(heading)], 2) * occ[:, :, None]
    return occ[lookup[r, j]], occ[lookup[r, i]], unit[lookup[r, j]], unit[lookup[r, i]]


def design():
    d, t, x, f, _ = build()
    h = development()[1]
    mask = t["quiet"]
    t = {key: z[mask] for key, z in t.items()}
    r, i, j = t["r"], t["i"], t["j"]
    labels = targets(d, t)
    a, b, u, v = directions(d, h, r, i, j)
    assert np.array_equal(a[:, :8].sum(1), t["step"])

    def time(z):
        return np.c_[z[:, :4].sum(1), z[:, 4:8].sum(1), z[:, 8:].sum(1), z[:, :8].any(1), z[:, 8:].any(1)]

    def sync(a, b):
        both = a & b
        return np.c_[both.sum(1), both.any(1), both[:, :4].sum(1), (a & ~b).sum(1), (~a & b).sum(1)]

    def orientation(a, b, sign=1, age=0):
        a, b = a[:, :8], b[:, :8]
        q = h[r, -1 - age, j]
        z = h[r, -1 - age, i]

        def face(p):
            w = np.deg2rad(p[:, 3])
            return np.c_[np.cos(w), np.sin(w)]

        def cosine(x, y):
            return (x * y).sum(-1)

        def align(x, y):
            dot = cosine(x, y[:, None])
            return np.c_[dot.sum(1) / 4, (dot > 0.70).any(1), (dot < -0.70).any(1)]

        origin = q[:, :2] - z[:, :2]
        look = origin / norm(origin).clip(min=1)[:, None]
        # Only projected from quantized bearings at a fixed length.
        spot = origin[:, None] + sign * a * 750
        spot = spot / norm(spot).clip(min=1)[:, :, None] * (norm(a) > 0)[:, :, None]
        consistent = cosine(spot, b)
        return np.c_[
            align(a, face(q)),
            align(b, face(z)),
            align(spot, face(z)),
            align(a, look),
            align(b, look),
            (consistent > 0.7).sum(1),
            (consistent > 0.7).any(1),
            cosine(a, b).sum(1) / 4,
        ]

    count = np.c_[time(a), time(b)]
    blocks = dict(
        ref=x[mask][:, f["assigned"]],
        count=count,
        now=sync(a[:, :8], b[:, :8]),
        old=sync(a[:, 8:], b[:, 8:]),
        shift=sync(a[:, :8], np.roll(b[:, :8], 4, axis=1)),
        angle=orientation(u, v),
        reverse=orientation(u, v, -1),
        past=orientation(u, v, age=2),
    )
    from foxgloveview16 import matrix

    forms = dict(
        state="ref",
        base="ref count",
        full="ref count now",
        old="ref count old",
        shift="ref count shift",
        angle="ref count now angle",
        reverse="ref count now reverse",
        past="ref count now past",
    )
    m, forms = matrix(blocks, forms)
    t.update(
        sync=(a[:, :8] & b[:, :8]).sum(1), pulse=a[:, :8].any(1), ally=b[:, :8].any(1), clock=d.seconds.to_numpy()[r]
    )
    print(
        "opportunities",
        len(r),
        len(np.unique(t["slot"])),
        d.series.iloc[r].nunique(),
        {k: z.sum() for k, z in labels.items()},
    )
    t["angle"] = blocks["angle"]
    t["cue"] = count
    t["kin"] = x[mask][:, f["basic"]][:, -22:]
    t["time"] = np.where(t["at"] <= 128, 0, np.where(t["at"] <= 256, 1, 2))
    for a in range(3):
        labels["bin" + str(a)] = labels["strike"] & (t["time"] == a)
    return d, t, m, forms, labels


def screens(d, trial, clock, uid, j, k, y, inputs, rows):
    # Secondary audit on the Salal clocks available at impact. This cache
    # requires a surviving attacker and roster agreement. Do not issue
    # operational calls using membership. Only visible, anonymous features.
    from foxgloveview16 import matrix

    with np.load(OUT / "salalbank-local.npz") as sf:
        g = pd.Index(sf["e"]).get_indexer(uid)
        valid = g >= 0
        r = trial[valid]
        n = g[valid]
        np.testing.assert_array_equal(r, sf["r"][n])
        np.testing.assert_array_equal(clock[valid], sf["clock"][n])
        seen = sf["geom"][n, :4, :5, 5:]
    a = np.arange(len(n))

    def visibility(actor):
        u = seen[a, :, actor[valid] - 5]
        view = u[:, :, :, 3].any(2)
        return np.c_[view[:, -1], view[:, :-1].any(1), u[:, -1, :, 6:8].max(1), u[:, :-1, :, 6:8].max((1, 2))]

    vision = np.c_[visibility(j), visibility(k)]
    hidden = ~visibility(k)[:, :2].any(1)
    print("salal sensitivity", len(r), hidden.sum())
    block = {name: z[valid] for name, z in inputs.items()}
    base = "common now kin cadence heard vision"
    m, forms = matrix(
        dict(block, vision=vision),
        dict(
            screen=base,
            angle=base + " head aid",
            early=base + " cutearly",
            rewind=base + " older",
            plain=base.replace(" vision", ""),
        ),
    )
    targets = {key: y[key][valid] for key in ["fire", "rapid", "reply", "survive", "second"]}
    for split, p in forecast(d, dict(r=r), m, forms, targets):
        for scope, mask in [("visible_control", r >= 0), ("without_screen", hidden)]:
            ci = bootstrap(d, r[mask])
            for label, v in targets.items():
                for name, ref in [("angle", "screen"), ("angle", "rewind"), ("early", "screen"), ("screen", "plain")]:
                    if split != "strict" and (label != "fire" or ref != "screen"):
                        continue
                    q = p[name][label][mask]
                    loss = (q - v[mask]) ** 2
                    rows.append(
                        dict(
                            part=scope,
                            label=label,
                            split=split,
                            model=name,
                            ref=ref,
                            n=len(q),
                            hits=v[mask].sum(),
                            rate=v[mask].mean(),
                            estimate=q.mean(),
                            brier=loss.mean(),
                            **ci((p[ref][label][mask] - v[mask]) ** 2 - loss),
                        )
                    )


def sensor(f, trial, clock, log, j, k):
    # Anonymous directions only. The acoustic renderer uses XYZ to
    # determine hypothetical in-range sectors. Ignore opaque source IDs.
    use = ((log[:, 5] == 3) | ((log[:, 5] == 2) & (log[:, 4] == 1))) & (log[:, 2] >= 0)
    z = log[use]
    idx = z[:, 0] * 1000000 + z[:, 1]
    assert (np.diff(idx) >= 0).all()
    end = trial * 1000000 + clock
    lo = np.searchsorted(idx, end - 63)
    hi = np.searchsorted(idx, end + 1)
    n = np.repeat(np.arange(len(j)), hi - lo)
    ix = np.repeat(lo, hi - lo) + np.arange(len(n)) - np.repeat((hi - lo).cumsum() - (hi - lo), hi - lo)
    lag = end[n] - idx[ix]
    assert np.all((lag >= 0) & (lag < 64))
    channel = (z[ix, 5] == 2).astype(int)
    src = z[ix, 2]
    age = np.array([0, 1, 32, 64])
    pos = f[:, ::-1, :, :3]
    u = np.searchsorted(age, lag, side="right") - 1
    weight = (lag - age[u]) / (age[u + 1] - age[u])

    def interp(actor):
        return pos[n, u, actor] * (1 - weight[:, None]) + pos[n, u + 1, actor] * weight[:, None]

    def direction(actor):
        delta = interp(src) - interp(actor[n])
        valid = (src != actor[n]) & (norm(delta) <= np.where(channel == 1, 2000, 1100)) & (f[n, 3 - u, src, 5] > 0)
        loc = (n[valid], channel[valid], lag[valid] // 8)
        friend = np.zeros((len(j), 2, 8), bool)
        np.logical_or.at(friend, loc, src[valid] >= 5)
        x = delta[valid, :2] / norm(delta[valid, :2]).clip(min=0.01)[:, None]
        mean = np.zeros((*friend.shape, 2))
        np.add.at(mean, loc, x)
        occ = (norm(mean) > 1e-5) & ~friend
        angles = np.rad2deg(np.arctan2(mean[:, :, :, 1], mean[:, :, :, 0]))
        sector = np.rint(angles / 45) * 45

        def align(frame, start=0):
            yaw = f[np.arange(len(j)), frame, actor, 3]
            alignment = (np.cos(np.deg2rad(sector - yaw[:, None, None])) * occ)[:, :, start:]
            return np.c_[alignment.sum(2) / 4, (alignment > 0.7).any(2)]

        return np.c_[occ.sum(2), occ.any(2), occ[:, :, 0]], align(-1), align(1), align(-1, 1)

    who = n[(channel == 1) & (src == j[n])]
    dt = lag[(channel == 1) & (src == j[n])]
    counts = np.bincount(who, minlength=len(j))
    last = np.full(len(j), 64)
    np.minimum.at(last, who, dt)
    a, b, c, l = direction(j)
    q, w, e, m = direction(k)
    return np.c_[counts.clip(max=8) / 4, last / 64, last <= 8], np.c_[a, q], b, w, np.c_[c, e], np.c_[l, m]


def impact(d, t, rows):
    """After a quiet pairing, re-evaluate only when j is actually injured.

    New, clearly later forecast clock. Match first preplant CT injury
    1..8s after a quiet pause, require both members of original pair
    alive through impact and no intervening shot or incoming gun damage
    for i. If duplicate predictions point at one hit, take latest pause.
    Choose nearest live CT among those free of such activity in that time.
    Compare against original i at the identical injury tick. Predict
    +1..192 ticks; half and second require no helper shot through +31
    or +63. No shooter identity in inputs, used only for reply outcomes.
    """
    from foxgloveview16 import matrix

    key, tick, log = events(d)
    r, j, i = t["r"], t["j"], t["i"]
    with np.load(OUT / "refugegrid-local.npz") as g:
        ek, et, ej, enemy = g["r"], g["tick"], g["j"], g["i"]
        assert g["off"][5] == 0
        pose = g["x"][:, [0, 1, 4, 5]]
    index = pd.MultiIndex.from_arrays([ek, et, ej])
    ix = index.get_indexer(pd.MultiIndex.from_arrays([key[r], tick[r] + t["lag"], j]))
    # Petalite lag is first positive opposing gun injury to j.
    available = (ix >= 0) & (t["lag"] >= 64) & (t["lag"] <= 512)
    a = np.flatnonzero(available)
    uid = ix[a]
    shot = log[(log[:, 5] == 2) & (log[:, 4] == 1) & (log[:, 2] >= 5)]
    hp = log[
        (log[:, 5] == 0)
        & (log[:, 4] == 1)
        & (log[:, 6] > 0)
        & (log[:, 2] >= 0)
        & (log[:, 3] >= 0)
        & (log[:, 2] // 5 != log[:, 3] // 5)
    ]
    hurts = hp[hp[:, 3] >= 5]

    def times(ev, col):
        return np.sort((ev[:, 0] * 10 + ev[:, col]) * 1000000 + ev[:, 1])

    def after(ts, clock, actor, rounds):
        base = (rounds * 10 + actor) * 1000000 + clock
        return np.minimum(99999, np.r_[ts, 10**15][np.searchsorted(ts, base + 1)] - base)

    pulses = times(shot, 2)
    hits = times(hurts, 3)
    live = pose[uid, -1, :, 5] > 0
    legal = live & (np.arange(10) >= 5) & (np.arange(10) != j[a, None])
    for ts in [pulses, hits]:
        legal &= after(ts, tick[r[a], None], np.arange(10)[None, :], key[r[a], None]) > t["lag"][a, None]
    loc = np.arange(len(a))
    valid = live[loc, j[a]] & legal[loc, i[a]]
    keep = first(uid, -tick[r[a]], np.zeros(len(uid)), valid)
    a = a[keep]
    uid = ix[a]
    legal = legal[keep]
    loc = np.arange(len(a))
    start = tick[r[a]]
    r, j, i = r[a], j[a], i[a]
    f = pose[uid]
    now = f[:, -1]
    gap = norm(now[:, :, :3] - now[loc, j, None, :3])
    k = np.where(legal, gap, np.inf).argmin(1)
    assert np.all(gap[loc, k] <= gap[loc, i])
    trial = ek[uid]
    clock = et[uid]
    close = gap[loc, k]
    moved = k != i
    vdeath = times(log[(log[:, 5] == 1) & (log[:, 3] >= 5)], 3)
    death = after(vdeath, clock, j, trial)

    def measure(helper):
        lag = after(pulses, clock, helper, trial)
        response = np.full(len(uid), 99999)
        for who in range(5):
            use = enemy[uid] == who
            response[use] = after(times(hp[hp[:, 3] == who], 2), clock, helper, trial)[use]
        reply = response <= 192
        fire = lag <= 192
        return (
            dict(
                fire=fire,
                rapid=lag < 32,
                half=fire & (lag >= 32),
                second=fire & (lag >= 64),
                reply=reply,
                delayed=reply & (response >= 64) & (lag >= 64),
                before=reply & (response < death),
                rescue=reply & (death > 192),
                late_death=(death >= 64) & (death <= 192) & (~reply),
                survive=death > 192,
            ),
            lag,
            response,
        )

    y, lag, reply = measure(k)
    old, lag_old, resp_old = measure(i)
    print("impact", len(k), "changed", moved.sum(), "rounds", len(np.unique(trial)), {z: v.sum() for z, v in y.items()})
    for use, name in [(r >= 0, "all"), (moved, "changed")]:
        ci = bootstrap(d, r[use])
        for field in y:
            u = y[field][use].astype(float)
            prev = old[field][use].astype(float)
            rows.append(
                dict(
                    part="rerank_" + name,
                    label=field,
                    n=len(u),
                    hits=u.sum(),
                    rate=u.mean(),
                    estimate=prev.mean(),
                    **ci(u - prev),
                )
            )

    def details(hidx, frame):
        x = f[loc, frame, hidx]
        v = f[loc, frame, j]
        bearing = np.degrees(np.arctan2(v[:, 1] - x[:, 1], v[:, 0] - x[:, 0]))
        distance = norm(v[:, :3] - x[:, :3]) / 1000
        return np.c_[
            distance,
            np.exp(-distance * 3),
            distance < 0.40,
            distance < 0.20,
            x[:, 5] / 100,
            x[:, 7] / 5000,
            x[:, 8] > 0,
            x[:, 9],
            x[:, 10],
            x[:, 14] > 0,
            np.cos(np.deg2rad(x[:, 3] - v[:, 3])),
            np.cos(np.deg2rad(x[:, 3] - bearing)),
        ]

    def kin(hidx):
        b = f[loc, 1, hidx]
        e = f[loc, -1, hidx]
        v = f[loc, 1, j]
        return np.c_[
            norm(b[:, :3] - e[:, :3]) / 125,
            (norm(b[:, :3] - v[:, :3]) - norm(e[:, :3] - v[:, :3])) / 125,
            np.cos(np.deg2rad(b[:, 3] - e[:, 3])),
            norm(f[loc, 0, hidx, :3] - b[:, :3]) / 125,
        ]

    victim = now[loc, j]
    common = np.c_[
        np.ones(len(a)),
        t["clock"][a] / 100,
        (clock - start) / 64,
        legal.sum(1),
        victim[:, 5] / 100,
        victim[:, 6] / 100,
        victim[:, 7] / 5000,
        victim[:, 14] > 0,
        t["gap"][a] / 1000,
        t["ready"][a],
        t["shared"][a],
        t["gun"][a] > 0,
        t["cue"][a],
    ]
    cadence, exposure, head, aid, older, cutearly = sensor(f, trial, clock, log, j, k)
    tools = np.c_[
        cadence, victim[:, 8] > 0, victim[:, 9], victim[:, 10], kin(j), (f[loc, 2, j, 5] - victim[:, 5]) / 100
    ]
    alt = np.c_[head, aid]
    inputs = dict(
        steps=alt[:, ::2],
        guns=alt[:, 1::2],
        cutearly=cutearly,
        cadence=tools,
        heard=exposure,
        head=head,
        aid=aid,
        older=older,
        common=common,
        old=details(i, -1),
        now=details(k, -1),
        stale=details(k, 0),
        kin=kin(k),
        kin_old=kin(i),
        audio=t["angle"][a],
    )
    screens(d, trial, clock, uid, j, k, y, inputs, rows)
    base = "common now kin cadence"
    heard = base + " heard"
    m, forms = matrix(
        inputs,
        dict(
            steps=heard + " steps",
            guns=heard + " guns",
            cutearly=heard + " cutearly",
            action=base,
            heard=heard,
            direction=heard + " head aid",
            victim=heard + " head",
            helper=heard + " aid",
            rewind=heard + " older",
            base="common",
            assigned="common now",
            stale="common stale",
            prior="common old",
            motion="common now kin",
            wrong="common now kin_old",
            cue="common now kin audio",
        ),
    )
    for split, p in forecast(d, dict(r=r), m, forms, y):
        ci = bootstrap(d, r)
        for label, v in y.items():
            for model, ref in [
                ("assigned", "base"),
                ("assigned", "prior"),
                ("assigned", "stale"),
                ("motion", "assigned"),
                ("motion", "wrong"),
                ("cue", "motion"),
                ("action", "motion"),
                ("heard", "action"),
                ("direction", "heard"),
                ("direction", "rewind"),
                ("direction", "victim"),
                ("direction", "helper"),
                ("direction", "cutearly"),
                ("direction", "steps"),
                ("direction", "guns"),
                ("cutearly", "heard"),
            ]:
                if split != "strict" and (model, ref) not in [
                    ("assigned", "base"),
                    ("assigned", "prior"),
                    ("action", "motion"),
                    ("direction", "heard"),
                    ("cutearly", "heard"),
                    ("direction", "guns"),
                    ("direction", "steps"),
                ]:
                    continue
                q = p[model][label]
                loss = (q - v) ** 2
                rows.append(
                    dict(
                        part="impact",
                        split=split,
                        label=label,
                        model=model,
                        ref=ref,
                        n=len(q),
                        hits=v.sum(),
                        rate=v.mean(),
                        estimate=q.mean(),
                        brier=loss.mean(),
                        **ci((p[ref][label] - v) ** 2 - loss),
                    )
                )
        for label, cuts in dict(
            fire=[0.4, 0.6], second=[0.2, 0.3], reply=[0.15, 0.25], late_death=[0.2, 0.3], rescue=[0.1, 0.2]
        ).items():
            if split != "strict" and label not in ("fire", "second", "reply"):
                continue
            for model in ["assigned", "action", "heard", "direction"]:
                if split != "strict" and model != "assigned":
                    continue
                for cut in cuts:
                    q = p[model][label]
                    s = first(trial, clock, q, q >= cut)
                    if len(s) < 20:
                        continue
                    ok = s[y[label][s]]
                    delay = lag if label in ("fire", "second") else death if label == "late_death" else reply
                    stats = bootstrap(d, r[s])(y[label][s].astype(float))
                    rows.append(
                        dict(
                            low=stats["low"],
                            high=stats["high"],
                            part="reaction",
                            split=split,
                            label=label,
                            model=model,
                            cut=cut,
                            n=len(s),
                            hits=len(ok),
                            miss=len(s) - len(ok),
                            rate=len(ok) / len(s),
                            estimate=q[s].mean(),
                            lead=np.median(delay[ok]) / 64 if len(ok) else np.nan,
                            fire=y["fire"][s].sum(),
                            reply=y["reply"][s].sum(),
                            save=y["rescue"][s].sum(),
                            survive=y["survive"][s].sum(),
                        )
                    )
                    if split == "strict" and (
                        (model == "assigned" and label == "second" and cut == 0.2)
                        or (model == "direction" and label == "fire" and cut == 0.60)
                    ):
                        for outcome in [y["rescue"], ~y[label]]:
                            b = s[outcome[s] & (moved[s] | (model == "direction"))]
                            if len(b):
                                l = b[(q[b] - p["heard"][label][b]).argmax()]
                                meta = d.iloc[r[l]]
                                print(
                                    "update",
                                    meta.demo,
                                    meta["round"],
                                    meta.seconds,
                                    t["lag"][a[l]],
                                    clock[l],
                                    "CT victim,old,new",
                                    j[l] - 4,
                                    i[l] - 4,
                                    k[l] - 4,
                                    "q",
                                    q[l],
                                    p["heard"][label][l],
                                    "step gun count",
                                    exposure[l, 6:8],
                                    "alignment",
                                    aid[l],
                                    "nearest gap",
                                    close[l],
                                    "fire/reply/death",
                                    lag[l],
                                    reply[l],
                                    death[l],
                                    "old",
                                    lag_old[l],
                                    resp_old[l],
                                )


def conditional(d, t, y, p, split, rows):
    # All fits use realized contact only on the training side. All held
    # windows receive a prediction even if no contact will occur.
    from exactbridge16 import partners

    r = t["r"]
    meta = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(meta, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    if split == "maps":
        folds = [(arena != k, arena == k) for k in np.unique(arena)]
    else:
        folds = partners(d, r[ix], 0, "both", split == "strict")
    gap = t["gap"] / 1000
    common = np.c_[np.ones(len(r)), gap, np.exp(-gap * 3), t["clock"] / 100, t["ready"], t["shared"], t["gun"] > 0]
    now = np.c_[common, t["kin"], t["cue"], t["sync"], t["sync"] > 0]
    designs = dict(prior=common[:, :1], space=common, move=now, sector=np.c_[now, t["angle"]])
    names = ["fire", "reply", "solo", "survive", "first"]
    target = np.column_stack([y[label] for label in names]).astype(float)
    output = {name: np.zeros_like(target) for name in designs}
    timed = np.zeros_like(target)
    prob = p["angle"]["strike"]
    predicted = np.column_stack([p["angle"]["bin" + str(k)] for k in range(3)])
    mass = predicted.sum(1)
    predicted[mass == 0] = 1 / 3
    predicted /= predicted.sum(1)[:, None]

    def fit(x, tr, te):
        q = x[tr]
        ridge = np.eye(x.shape[1]) * 25
        ridge[0, 0] = 0
        theta = np.linalg.solve(q.T @ q + ridge, q.T @ target[tr])
        return (x[te] @ theta).clip(0, 1)

    hit = y["strike"]
    for a, b in folds:
        train = a[g] & hit
        test = b[g]
        for name, z in designs.items():
            output[name][test] = fit(z, train, test)
        for k in range(3):
            timed[test] += predicted[test, k, None] * fit(now, train & (t["time"] == k), test)
    output["timed"] = timed
    for scope, s in [("conditional", hit), ("joint", r >= 0)]:
        ci = bootstrap(d, r[s])
        for col, label in enumerate(names):
            truth = target[s, col]
            preds = {k: z[s, col] * (1 if scope == "conditional" else prob[s]) for k, z in output.items()}
            if scope == "joint":
                preds["direct"] = p["angle"][label][s]
            for model, ref in [
                ("space", "prior"),
                ("move", "space"),
                ("sector", "move"),
                ("timed", "move"),
                ("prior", "direct"),
                ("move", "direct"),
                ("move", "prior"),
            ]:
                if ref not in preds:
                    continue
                if split != "strict" and (model, ref) not in [
                    ("move", "prior"),
                    ("move", "direct"),
                    ("sector", "move"),
                ]:
                    continue
                q = preds[model]
                loss = (q - truth) ** 2
                rows.append(
                    dict(
                        part=scope,
                        split=split,
                        label=label,
                        model=model,
                        ref=ref,
                        n=len(q),
                        rate=truth.mean(),
                        estimate=q.mean(),
                        brier=loss.mean(),
                        **ci((preds[ref] - truth) ** 2 - loss),
                    )
                )
    for name, z in output.items():
        p[name] = {key: prob * z[:, col] for col, key in enumerate(names)}


def evaluate(d, t, y, p, split, rows):
    r = t["r"]
    for scope, s in [("all", r >= 0), ("both", t["pulse"] & t["ally"]), ("step", t["pulse"])]:
        ci = bootstrap(d, r[s])
        if split != "strict" and scope != "all":
            continue
        for key, v in y.items():
            if key.startswith("bin") or (scope != "all" and key not in ["strike", "fire", "reply", "solo", "survive"]):
                continue
            for model, ref in [
                ("full", "base"),
                ("base", "state"),
                ("shift", "base"),
                ("old", "base"),
                ("angle", "full"),
                ("angle", "reverse"),
                ("angle", "past"),
            ]:
                if (
                    split != "strict" or scope != "all" or key not in ["strike", "fire", "reply", "solo", "survive"]
                ) and (model, ref) not in [("full", "base"), ("angle", "full")]:
                    continue
                q = p[model][key][s]
                loss = (q - v[s]) ** 2
                rows.append(
                    dict(
                        part=scope,
                        label=key,
                        model=model,
                        ref=ref,
                        split=split,
                        n=len(q),
                        hits=v[s].sum(),
                        rate=v[s].mean(),
                        estimate=q.mean(),
                        brier=loss.mean(),
                        **ci((p[ref][key][s] - v[s]) ** 2 - loss),
                    )
                )
    conditional(d, t, y, p, split, rows)
    for label, cuts in dict(
        strike=[0.25, 0.4], fire=[0.05, 0.10, 0.15], reply=[0.02, 0.05], solo=[0.1, 0.15], survive=[0.15, 0.25]
    ).items():
        for model in ["base", "angle"] if label == "strike" else ["angle", "move", "prior", "sector"]:
            if split != "strict" and (label not in ["strike", "fire", "reply"] or model not in ["angle", "move"]):
                continue
            q = p[model][label]
            for cut in cuts:
                a = first(t["slot"], t["clock"], q, q >= cut)
                if len(a) < 25:
                    continue
                ok = a[y[label][a]]
                stats = bootstrap(d, r[a])(y[label][a].astype(float))
                rows.append(
                    dict(
                        part="first",
                        split=split,
                        label=label,
                        model=model,
                        cut=cut,
                        n=len(a),
                        hits=len(ok),
                        miss=len(a) - len(ok),
                        rate=len(ok) / len(a),
                        low=stats["low"],
                        high=stats["high"],
                        estimate=q[a].mean(),
                        lead=np.median(t["at"][ok]) / 64 if len(ok) else np.nan,
                        early=np.median(t["earliest"][ok]) / 64 if len(ok) else np.nan,
                        strike=y["strike"][a].sum(),
                        fire=y["fire"][a].sum(),
                        first=y["first"][a].sum(),
                        reply=y["reply"][a].sum(),
                        save=y["save"][a].sum(),
                        revenge=y["revenge"][a].sum(),
                        survive=y["survive"][a].sum(),
                        won=y["win"][a].sum(),
                    )
                )
                if split == "strict" and label == "fire" and cut == 0.10 and model == "move":
                    for v in [y["save"], y["revenge"], y["solo"], ~y["strike"]]:
                        u = a[v[a]]
                        if not len(u):
                            continue
                        k = u[(q[u] + 0.05 * (t["sync"][u] > 0)).argmax()]
                        meta = d.iloc[r[k]]
                        print(
                            meta.demo,
                            meta["round"],
                            meta.seconds,
                            "CT focal nearest",
                            t["j"][k] - 4,
                            t["i"][k] - 4,
                            "p",
                            q[k],
                            p["angle"]["strike"][k],
                            {
                                z: t[z][k].item()
                                for z in [
                                    "gap",
                                    "step",
                                    "other",
                                    "sync",
                                    "gun",
                                    "at",
                                    "earliest",
                                    "covering",
                                    "answer",
                                    "reply",
                                    "death",
                                    "win",
                                ]
                            },
                        )
    if split != "strict":
        return
    both = t["pulse"] & t["ally"]
    for part, s in [
        ("both", both),
        ("onebin", both & (t["step"] == 1) & (t["other"] == 1)),
        ("actual", both & y["strike"]),
    ]:
        for side in [True, False]:
            a = s & ((t["sync"] > 0) == side)
            if a.sum() < 15:
                continue
            rows.append(
                dict(
                    part="observed_" + part,
                    model="sync" if side else "apart",
                    n=a.sum(),
                    gap=t["gap"][a].mean(),
                    strike=y["strike"][a].sum(),
                    fire=y["fire"][a].sum(),
                    reply=y["reply"][a].sum(),
                    save=y["save"][a].sum(),
                    survive=y["survive"][a].sum(),
                    won=y["win"][a].sum(),
                )
            )


def main():
    d, t, m, f, y = design()
    rows = []
    for split, p in forecast(d, t, m, f, y):
        evaluate(d, t, y, p, split, rows)
    impact(d, t, rows)
    pd.DataFrame(rows).to_csv(OUT / "rhodoniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
