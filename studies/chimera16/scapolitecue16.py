"""Scapolite. Does a helper's step bearing predict a return hit once
nearby gunfire, their own steps, occlusion and ongoing motion matter?

Same development clocks as Anorthite. At fresh opposing gun damage,
both original players live and no one dies on that tick. Forecast every
quiet helper with no personal shot or damage on -31..0 and no estimated
enemy screen at zero, including missing responses and later deaths.
Primary before scoring is strict held Brier for personal gun damage to
the shooter within 128 ticks or earlier round end, masked versus ring.
Both share Anorthite's current personal telemetry, coarse sector history
and delayed peer gun buffer. Both receive identical short step times,
activity and friendly masks, with a likelihood for possible gun locations
to have been in range. Masked adds directional consistency. All secondary
tests are exploratory. Gains reduce error. Series intervals resample
whole series with fits fixed. Strict excludes teams, event and map.
Teams and maps are overlapping development refits.

Only the helper gets the new simulated signal. Reconstruct anonymous
personal pulses on -47..0. Use interpolated replay poses through impact.
Remove each eight-tick bin containing another friendly's steps within
1100 units. Fresh reproduces the earlier 600-unit proxy with 30-degree
sectors relative to impact yaw. Masked additionally drops steps if a
gun fired within 1600 units in the previous eight ticks including the
same tick, a personal step occurred in the preceding four including
that tick, or a static ear-to-foot ray is blocked beyond 480. The ray
only affects whether a simulated message is delivered. All limits are
stress assumptions, not calibrated game acoustics. There are no measured
sounds, communications, hearing, awareness or intentions. The common
input retains its ordinary broad step history, even in stress tests.

Evaluate the compatibility of 160 possible shooter locations with each
step as in Anorthite. Ring retains the radial term and broadens the
angular likelihood to all directions. Masked tests both sides against
unsigned, averaging likelihoods for each actual and reflected bearing.
Rotate turns all sectors 90 degrees. Rewind reverses elapsed time only
for the geometric projection. Stand uses the impact listener position for
all pulses. Back walks the reversed prior path. Lock treats every pulse
as current. Coarse rounds times into 8-tick bins. Noisy quantizes time,
drops 20 percent of step messages and shifts half by a neighboring
sector, with a fixed seed. Other ranges and masks are sensitivity tests.
No raw opposing coordinates enter a forecast. Near step filtering itself
simulates some range knowledge, even when sectors are omitted.

After primary scoring, test the close-gun alternative. Blast takes
anonymous 30 degree personal gun sectors in the SAME short window and
nominal 600-unit radius. Suppress a bin with another friendly gun
report within 2000 units. Keep the reference step masking indicators.
Blast_count omits direction and geometry. Prior omits just tick zero.
Current uses only -7..0. History drops gun emissions in
the last 8 ticks. Boom extends range to 1600. Vary perturbs the 600-unit
gun radius by up to 150 units per listener / event and coarsens
timestamps. Approx also randomly drops 20 percent of the remaining
emissions and shifts half the bearings by one sector, one fixed seed. Combined
adds masked pulses to Blast. Together adds the unattenuated Fresh
steps. The nominal short range encodes a privileged proximity flag,
including at the wound tick. No claim that a real player or system can
make this distinction. Gun suppresses recent weapon noise, Self removes
overlapping personal steps, Occluded applies the ray limit alone, Plain
uses the gun/self exclusions. Old and New split the masked steps at
24 ticks. Wide relaxes range to 1100 dropping the wall check. Shadow
keeps only Fresh steps removed by the full mask.

Acquisition outcomes describe horizontal angular alignment only. No actual sight or
intention is implied. They use the current true opponent bearing on ticks
0,8,..,64, restricted to ticks before personal fire and requiring both
players alive. Ready is within 20 degrees of the opponent at impact.
New requires initial error greater than 30 and first centering within
20 on +16..64 following at least a 20 degree yaw change. Distinct also
requires that fixed yaw and a continuation of the previous eight ticks
of yaw velocity (90-degree cap) could not have centered by that time
with otherwise unchanged trajectories. Motion after the injury only
defines outcomes. No such motion selects forecasts. Pay adds subsequent
return damage to New, hold is Ready with return damage, safe requires
damage and survival, trade is a surviving gun trade in the original
order. Ahead needs personal fire and return damage both at least
one second after impact. Alerts take the first crossing per round with
highest score at ties. Lead is seconds to correct event. Before counts
those correct calls at least one second before first personal discharge.
"""

import numpy as np
import pandas as pd
from anorthitecue16 import individual
from epidotecue16 import angle, dist, norm
from garnetcue16 import stats
from hematitecue16 import mesh_for
from history16 import OUT
from labradoritecue16 import cosine, sine, wrap
from onyxcue16 import alerts
from peonycue16 import slot
from sight16 import clear
from tourmalinitecue16 import listener, pooled, routes
from zirconolitecue16 import compass, foundation, load, packets, partial_ridge, sources, support


def prepare(t, c):
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
        )
        assert e.min() >= 0
        x = a["x"][e]
        off = a["off"]
    with np.load(OUT / "popfire-local.npz") as a:
        raw = a["events"]
    # Construct only pre-impact step observations.
    ev = raw[((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1))) & (raw[:, 2] >= 0)]
    l, h = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    size = h - l
    u = np.repeat(np.arange(len(l)), size)
    pos = np.arange(len(u)) + (l - size.cumsum() + size)[u]
    age = t["tick"][u] - ev[pos, 1]
    ok = (age >= 0) & (age <= 55)
    src = ev[pos[ok], 2]
    foot = ev[pos[ok], 5] == 3
    u, age = u[ok], age[ok]
    g = c["g"]
    n = t["size"][u]
    j = np.repeat(np.arange(len(u)), n)
    i = t["begin"][u[j]] + np.arange(len(j)) - (n.cumsum() - n)[j]
    assert np.all(g[i] == u[j])
    rec = c["j"][i]
    right = off.searchsorted(-age[j])
    left = right - 1
    alpha = ((-age[j] - off[left]) / (off[right] - off[left]))[:, None]
    assert (off[right] <= 0).all()

    def at(actor):
        return x[u[j], left, actor, :3] * (1 - alpha) + x[u[j], right, actor, :3] * alpha

    origin = at(rec)
    delta = at(src[j]) - origin
    radius = norm(delta)
    dt = age[j]
    friend = (src[j] // 5) == (rec // 5)
    own = src[j] == rec
    friendly = foot[j] & friend & ~own & (radius <= 1100)
    mask = np.zeros((len(g), 8), bool)
    mask[i[friendly], dt[friendly] // 8] = True

    def since(m, span):
        z = np.zeros((len(g), 64), bool)
        z[i[m], dt[m]] = True
        return np.logical_or.reduce([z[:, a : a + 48] for a in range(span)])

    gun = since(~foot[j] & (radius <= 1600), 8)
    selfstep = since(foot[j] & own, 4)
    shotmask = np.zeros_like(mask)
    ally = (~foot[j]) & friend & ~own & (radius <= 2000)
    shotmask[i[ally], dt[ally] // 8] = True
    reports = (~foot[j]) & ~own & (dt < 48) & (radius <= 1600) & ~shotmask[i, dt // 8]
    assert not friend[reports].any()
    si = i[reports]
    times = dt[reports]
    ranges = radius[reports]
    bearings = ((angle(delta[reports]) - c["yaw"][si] + 15) // 30).astype(int) % 12
    fuzzy = np.random.default_rng(824).uniform(450, 750, len(si))
    rng = np.random.default_rng(123)
    skew = (bearings + rng.choice([-1, 0, 1], len(si), p=[0.25, 0.5, 0.25])) % 12
    take = rng.random(len(si)) > 0.2

    def shots(ok, coarse=False, bearings=bearings):
        when = times // 8 * 8 + 4 if coarse else times
        a, b, k = np.unique(np.c_[si[ok], when[ok], bearings[ok]], axis=0).T
        return dict(i=a, age=b, sector=k, pose=c["p"][:, 5])

    keep = foot[j] & ~own & (dt < 48) & (radius <= 1100) & ~mask[i, dt // 8]
    assert not friend[keep].any()
    pulse = i[keep]
    age = dt[keep]
    delta = delta[keep]
    radius = radius[keep]
    ear = origin[keep].copy()
    ground = ear + delta
    ear[:, 2] += 56
    ground[:, 2] += 4
    open_ = np.zeros(len(age), bool)
    arenas = c["f"]["map"].to_numpy()[pulse]
    for arena in np.unique(arenas):
        scene, mesh, tri = mesh_for(arena)
        row = np.flatnonzero(arenas == arena)
        open_[row] = clear(scene, ear[row], ground[row])
        del scene, mesh, tri
    near = radius <= 600
    free = ~gun[pulse, age]
    still = ~selfstep[pulse, age]
    wall = (radius <= 480) | open_
    base = near & free & still & wall
    az = ((angle(delta) - c["yaw"][pulse] + 15) // 30).astype(int) % 12

    def card(test, sector=az, dt=age):
        a, b, k = np.unique(np.c_[pulse[test], dt[test], sector[test]], axis=0).T
        return dict(i=a, age=b, sector=k, pose=c["p"][:, 5])

    rng = np.random.default_rng(31002)
    noisy = (az + rng.choice([-1, 0, 1], len(az), p=[0.25, 0.5, 0.25])) % 12
    bucket = age // 8 * 8 + 4
    cards = dict(
        fresh=card(near),
        masked=card(base),
        gun=card(near & free),
        self=card(near & still),
        occluded=card(near & wall),
        plain=card(near & free & still),
        coarse=card(base, dt=bucket),
        noisy=card(base & (rng.random(len(az)) > 0.2), noisy, bucket),
        wide=card(free & still),
        old=card(base & (age >= 24)),
        new=card(base & (age < 24)),
    )
    cards.update(
        blast=shots(ranges <= 600),
        history=shots((ranges <= 600) & (times >= 8)),
        vary=shots(ranges <= fuzzy, True),
        prior=shots((ranges <= 600) & (times > 0)),
        current=shots((ranges <= 600) & (times < 8)),
        approx=shots((ranges <= fuzzy) & take, True, skew),
        boom=shots(ranges <= 1600),
        shadow=card(near & ~base),
    )
    # The following labels never become inputs to forecasts.
    same = src[j[keep]] == t["k"][g[pulse]]

    def seen(m):
        return np.bincount(pulse[m], minlength=len(g)) > 0

    c["audit"] = dict(
        same=seen(base & same),
        other=seen(base & ~same),
        loud=seen(near & ~free),
        self=seen(near & ~still),
        wall=seen(near & ~wall),
    )
    return x, cards, mask


def effects(t, c, x):
    g = c["g"]
    clock = np.arange(0, 65, 8)
    col = c["off"].searchsorted(clock)
    assert np.array_equal(c["off"][col], clock)
    player = c["p"][:, col]
    opp = x[g[:, None], col, t["k"][g, None]]
    yaw = player[:, :, 3]
    old = c["p"][:, 3, 3]
    assert c["off"][3] == -8
    initial = yaw[:, 0, None]
    target = angle(opp[:, :, :2] - player[:, :, :2])
    np.testing.assert_allclose(dist(target[:, 0], c["yaw"]), abs(c["target"]), atol=1e-4)
    valid = (player[:, :, 5] > 0) & (opp[:, :, 5] > 0) & (c["shot"][:, None] > clock)
    hold = dist(initial, target)
    pace = wrap(initial - old[:, None]) / 8
    drift = dist(initial + (pace * clock).clip(-90, 90), target)
    actual = dist(yaw, target)
    row = np.arange(len(g))

    def first(error):
        return np.where(valid & (error <= 20), clock, 999).min(1)

    turn = first(actual)
    ready = turn == 0
    total = dist(yaw, initial)
    end = total[row, (turn // 8).clip(max=8)]
    change = (hold[:, 0] > 30) & (turn >= 16) & (turn <= 64) & (end >= 20)
    distinct = change & (first(hold) > turn) & (first(drift) > turn)
    p = c["p"]
    travel = norm(p[:, 5, :2] - p[:, 3, :2])
    flat = dist(p[:, [2, 3, 4], 3], initial).max(1) < 3
    c.update(
        ready=ready,
        still=flat,
        position=(travel <= 8),
        new_time=turn,
        actual=actual,
        unique=distinct,
        yaw_pace=pace[:, 0],
        offaxis=(hold[:, 0] > 30),
    )
    y = c["y"]
    hit = y["hit"]
    after = hit & (c["shot"] <= c["hit"])
    return dict(
        hit=hit,
        ready=ready,
        hold=ready & hit,
        new=change,
        distinct=distinct,
        pay=change & after,
        net=distinct & after,
        late=after & (c["shot"] >= 64),
        safe=y["clean"],
        trade=y["trade"],
        lost=c["lost"] <= 128,
        turn=y["toward"],
        win=y["win"],
    )


def sector(t, c, card, targets, variant, limit=600):
    i = card["i"]
    dt = card["age"]
    code = card["sector"]
    elapsed = 47 - dt if variant == "rewind" else dt
    if variant == "lock":
        elapsed = np.zeros_like(dt)
    offset = c["off"]
    right = offset.searchsorted(-elapsed)
    left = right - 1
    alpha = ((-elapsed - offset[left]) / (offset[right] - offset[left])).astype("f")[:, None]
    loc = c["p"][i, left, :3] * (1 - alpha) + c["p"][i, right, :3] * alpha
    here = c["p"][i, 5, :3]
    if variant == "stand":
        loc = here
    if variant == "back":
        loc = 2 * here - loc
    if variant == "rotate":
        code = (code + 3) % 12
    xyz = targets[c["g"][i]].copy()
    xyz[:, :, 2] = t["anchor"][c["g"][i], 2, None]
    diff = xyz - loc[:, None, :]
    distance = norm(diff)
    dx, dy = diff[:, :, 0], diff[:, :, 1]
    sigma = (45 + elapsed * 1.6).astype("f")[:, None]

    def angle_fit(sign):
        center = c["yaw"][i] + 30 * code * sign
        ux = cosine(center).astype("f")[:, None]
        uy = sine(center).astype("f")[:, None]
        along = dx * ux + dy * uy
        width = np.maximum(0, abs(dy * ux - dx * uy) - 0.27 * np.maximum(0, along))
        return np.exp(-0.5 * (np.hypot(width, np.maximum(0, -along)) / sigma) ** 2)

    if variant == "ring":
        align = 1
    elif variant == "unsigned":
        align = 0.5 * (angle_fit(1) + angle_fit(-1))
    else:
        align = angle_fit(1)
    reach = 1 / (1 + np.exp(((distance - limit) / sigma).clip(-30, 30)))
    quality = align * reach if variant != "angle" else align
    pulse, rev = np.unique(64 * i + dt, return_inverse=True)
    n = len(c["g"])
    q = np.zeros((len(pulse), targets.shape[1]), "f")
    np.maximum.at(q, rev, quality)
    ids, first = np.unique(pulse // 64, return_index=True)
    count = np.bincount(pulse // 64, minlength=n)
    logs = np.zeros((n, targets.shape[1]), "f")
    strength = np.log1p(4 * (0.07 + 0.93 * q) ** 0.75)
    logs[ids] = np.add.reduceat(strength, first, axis=0) / np.sqrt(count[ids, None])
    return logs


def train(t, c, cards, mask, y):
    pack, _ = packets(t, c)
    z = routes(t, c)
    g = c["g"]
    prior, estimate = support(z, t)
    local = prior + listener(z, pack[0][0])
    solo = estimate(local)
    common, h = foundation(t, c, estimate(prior), solo)
    xy = sources(t)
    _, _, pose, _, memory = pack[16]
    observed = compass(xy[g], pose)
    any_gun = memory.any(1)
    others = np.bincount(g, weights=any_gun)[g] - any_gun
    init = local + pooled(t, listener(observed, memory))
    baseline = estimate(init)
    base = np.c_[common, others, others * h["near"], 2 * (baseline - solo)]
    model = partial_ridge(t, c, base, y)
    sets = {k: {} for k in t["folds"]}

    def fit(name, *args):
        x = np.column_stack(args)
        assert np.isfinite(x).all()
        for split, (p, _) in model(x, None).items():
            sets[split][name] = p.clip(0.0001, 0.9999)

    fit("buffer", np.zeros((len(g), 0)))
    source = {"buffer": baseline[:, :2]}
    blocks = {}
    for key, card in cards.items():
        activity, logits = individual(t, c, card, mask, 0, 6, xy)
        fit(key + "_count", activity)
        modes = [key, "ring"]
        if key in ["fresh", "masked", "blast"]:
            modes.extend(["unsigned", "rotate", "rewind", "stand", "back", "lock", "angle"])
        for variant in modes:
            name = key if key == variant else key + "_" + variant
            weight = sector(t, c, card, xy, variant, dict(wide=1100, boom=1600).get(key, 600))
            if variant == key and key not in ("wide", "boom"):
                np.testing.assert_allclose(logits, weight, atol=2e-5)
            now = estimate(init + weight)
            source[name] = now[:, :2]
            addition = 3 * (now - baseline)
            fit(name, activity, addition)
            blocks[name] = (activity, addition)
    for key, step in [("combined", "masked"), ("together", "fresh")]:
        # Activity starts with eight common availability controls.
        a, b = blocks[step]
        assert np.all(a[:, :8] == blocks["blast"][0][:, :8])
        fit(key, *blocks["blast"], a[:, 8:], b)
    for key, truth in [("buffer", 0.03742833), ("fresh", 0.037273)]:
        err = ((sets["strict"][key][:, 0] - y[:, 0]) ** 2)[c["ok"]].mean()
        assert abs(err - truth) < 1e-6, err
    return sets, source


def score(t, c, cards, y, tests, sets, source, rows):
    g = c["g"]
    ok = c["ok"]
    sensed = {k: np.bincount(v["i"], minlength=len(g)) > 0 for k, v in cards.items()}
    active = sensed["masked"]
    full = sensed["fresh"]
    a = c["audit"]
    groups = dict(
        all=ok,
        step=ok & active,
        dropped=ok & full & ~active,
        none=ok & ~full,
        fresh=ok & full,
        older=ok & active & ~sensed["new"],
        latest=ok & sensed["new"],
        clean=ok & active & c["clear"],
        started=ok & active & ~c["still"],
        still=ok & active & c["still"],
        stopped=ok & active & c["position"],
        ready=ok & active & c["ready"],
        off=ok & active & c["offaxis"],
        same=ok & a["same"],
        other=ok & a["other"] & ~a["same"],
        crowded=ok & a["other"] & a["same"],
        no_gun=ok & active & ~c["audio"][:, 1, 0].any(1),
        blast=ok & sensed["blast"],
        current=ok & sensed["current"],
        posture=ok & c["ready"],
        offaxis=ok & c["offaxis"],
        open=ok & active & c["initial"] & c["clear"],
        gun_mask=ok & a["loud"],
    )
    fixed = np.c_[sine(c["target"]), cosine(c["target"])]

    def pair(test, split, name, ref, group, m, v, p, q):
        i = np.flatnonzero(m)
        if len(i) < 50:
            return
        err = ((p[i] - v[i]) ** 2).sum(1)
        old = ((q[i] - v[i]) ** 2).sum(1)
        extra = {}
        if v.shape[1] == 1:
            extra.update(events=int(v[i].sum()), rate=v[i].mean(), expected=p[i].mean(), reference=q[i].mean())
        rows.append(
            dict(
                test=test,
                split=split,
                model=name,
                ref=ref,
                subset=group,
                n=len(i),
                wounds=len(np.unique(g[i])),
                err=err.mean(),
                prev=old.mean(),
                gain=(old - err).mean(),
                **extra,
                **stats(c["f"].iloc[i], old - err),
            )
        )

    pairs = [
        ("blast", "buffer"),
        ("blast", "prior"),
        ("blast", "current"),
        ("blast", "approx"),
        ("blast", "fresh"),
        ("blast", "history"),
        ("blast", "boom"),
        ("blast", "vary"),
        ("blast_count", "buffer"),
        ("blast", "masked"),
        ("combined", "blast"),
        ("together", "blast"),
        ("masked", "fresh"),
        ("masked", "buffer"),
        ("fresh", "buffer"),
        ("old", "new"),
    ]
    for name in cards:
        pairs.extend([(name, name + "_ring"), (name, name + "_count")])
        if name in ("fresh", "masked", "blast"):
            pairs.append((name + "_ring", name + "_count"))
            for suffix in ["unsigned", "rotate", "rewind", "stand", "back", "lock", "angle"]:
                pairs.append((name, name + "_" + suffix))
        else:
            pairs.extend([(name, "masked"), (name, "buffer")])
    for name, ref in pairs:
        if name in source and ref in source:
            pair("source", "fixed", name, ref, "all", ok, fixed, source[name], source[ref])
        for split, bank in sets.items():
            for j, test in enumerate(tests):
                if test not in ("hit", "trade", "safe", "pay", "hold") and (name, ref) not in {
                    ("masked", "masked_ring"),
                    ("masked", "fresh"),
                    ("masked", "buffer"),
                    ("fresh", "buffer"),
                    ("blast", "buffer"),
                    ("blast", "blast_ring"),
                    ("blast", "blast_count"),
                    ("approx", "buffer"),
                    ("prior", "buffer"),
                    ("combined", "blast"),
                    ("together", "blast"),
                    ("masked", "masked_unsigned"),
                    ("masked", "masked_rotate"),
                }:
                    continue
                sub = {"all": ok}
                if (
                    split == "strict"
                    and test in ("hit", "pay")
                    and (name, ref)
                    in {
                        ("masked", "masked_ring"),
                        ("masked", "buffer"),
                        ("fresh", "buffer"),
                        ("blast", "buffer"),
                        ("blast", "blast_ring"),
                    }
                ):
                    sub = groups
                for label, m in sub.items():
                    pair(test, split, name, ref, label, m, y[:, [j]], bank[name][:, [j]], bank[ref][:, [j]])

    frame = c["f"]
    bank = sets["strict"]
    z = dict(r=t["r"][g], tick=t["tick"][g])
    for task, lag, threshold in [
        ("hit", "hit", 0.30),
        ("trade", "killed", 0.10),
        ("late", "hit", 0.08),
        ("pay", "hit", 0.05),
        ("safe", "hit", 0.25),
    ]:
        j = tests.index(task)
        for key in (
            "buffer",
            "fresh",
            "masked",
            "masked_count",
            "masked_ring",
            "masked_unsigned",
            "noisy",
            "blast",
            "vary",
            "together",
            "prior",
            "approx",
            "current",
        ):
            p = bank[key][:, j]
            at = alerts(z, 0, ok & (p >= threshold), p)
            if len(at) < 10:
                continue
            good = at[y[at, j] > 0]
            rows.append(
                dict(
                    test="calls_" + task,
                    split="strict",
                    subset="all",
                    model=key,
                    n=len(at),
                    events=len(good),
                    rate=len(good) / len(at),
                    expected=p[at].mean(),
                    threshold=threshold,
                    lead=np.median(c[lag][good]) / 64 if len(good) else np.nan,
                    second=(c[lag][good] >= 64).sum(),
                    before=((c["shot"][good] >= 64) & (c["shot"][good] <= c[lag][good])).sum(),
                    **stats(frame.iloc[at], y[at, j]),
                )
            )

    for name, ref in [("masked", "masked_ring"), ("fresh", "buffer"), ("blast", "buffer")]:
        p = bank[name][:, 0]
        q = bank[ref][:, 0]
        ids = alerts(z, 0, ok & (p >= 0.30), p)
        card = cards[name]
        for title, sel in [
            ("react", c["unique"] & c["y"]["hit"]),
            ("miss", ~c["y"]["hit"]),
            ("late", c["y"]["trade"] & (c["shot"] >= 64)),
            ("held", c["ready"] & c["y"]["trade"]),
        ]:
            take = ids[sel[ids] & sensed[name][ids]]
            if not len(take):
                continue
            i = take[np.argmax((p - q)[take])]
            w = g[i]
            when = card["i"] == i
            rec = frame.iloc[i]
            print(
                "EX",
                title,
                name,
                rec.demo,
                rec["round"],
                z["r"][i],
                z["tick"][i],
                slot(c["j"][i]),
                slot(t["k"][w]),
                "wounded",
                slot(t["v"][w]),
                "p/q",
                p[i].round(4),
                q[i].round(4),
                "ages/sectors",
                list(zip(card["age"][when].tolist(), card["sector"][when].tolist())),
                "errors",
                c["actual"][i].round().tolist(),
                "first_center shot hit fall kill lost",
                *(int(c[k][i]) for k in ("new_time", "shot", "hit", "victim_fell", "killed", "lost")),
                flush=True,
            )


def main():
    t, c = load()
    x, cards, mask = prepare(t, c)
    labels = effects(t, c, x)
    print({k: int(v[c["ok"]].sum()) for k, v in labels.items()})
    y = np.column_stack(list(labels.values())).astype(float)
    sets, source = train(t, c, cards, mask, y)
    rows = []
    score(t, c, cards, y, list(labels), sets, source, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scapolitecue.csv", index=False, float_format="%.9f")
    print(
        df.loc[
            (df.test == "hit")
            & (df.subset == "all")
            & (df.split == "strict")
            & df.model.isin(["fresh", "masked", "blast"]),
            ["model", "ref", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
