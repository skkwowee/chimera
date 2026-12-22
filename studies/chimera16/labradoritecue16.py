"""Labradorite. Does a teammate start a sharp turn after a gun injury?

Development only, forecast the end of the injury tick. Use Feldspar's
unambiguous preplant wounds with a full second since freeze and since
the recipient's last gun injury. No same-tick deaths, round still live,
both duelists alive and two or more live allies excluding the victim.
Each such ally is a helper opportunity if they received no HP damage
and never discharged a gun in -31..0 and have no potential enemy screen
at zero. Never require a later survival, shot, view or remaining time.

Fixed primary before scoring. Score the first excursion of >=25 degrees
from current yaw at ticks +8,16,24,32, three categories positive yaw,
negative yaw or none. Missing after death or round end counts no new
turn. Compare Signed to Unsigned on summed three-way Brier across ALL
eligible helpers. Signed adds the SIDE of the latest anonymous gun
report (-7..0). Both see its presence, angular magnitude, broad activity,
history, friendly locations, movement, facing, wall probes and victim
angle, anonymous screen flags. Earlier sound directions and current
step directions also enter both. All predictions assume the wound and
friendly telemetry available immediately. Positive differences reduce
Brier. Refits at strict team+event+map exclusion, teams+event and maps
overlap. Whole series intervals fix the fitted forecasts. Repeated
wounds in one round may overlap. No validation or confirmation data.

The hearing model matches Salal. Interpolate at event time, mask an
entire channel and 8-tick window if a different friendly source could be
heard, take 2000 and 1100 units for gun and step. Encode only occupancy
of anonymous 30 degree audio sectors relative to listener yaw at the
decision. No actual speaker or range in features. Screen flags proxy
potential LOS with scope, smoke and flash. No verified hearing, intent,
causality or proof of awareness. Peer substitutes the other live ally's
most recent relative gun sectors. Old substitutes the previous bin.
Shift rotates sectors 90 degrees. Motion omits anonymous sound.
No_step omits current step side. Oracle is spectator-only true shooter geometry.

Secondary endpoints use the original shooter's frozen bearing at impact.
Toward needs a sharp turn that reduces yaw error by >=20 degrees, ending
within 30 degrees. Pointed requires a first personal discharge within a
second, with preceding sampled yaw within 20 degrees of the original
bearing. This cannot resolve shot aim. Hit and Clean are real firearm HP
on the shooter by 128 ticks, Clean also requires the helper surviving
through the earlier of 128 ticks and round end. Trade requires the shooter
gun-killing the victim first, this helper subsequently gun-killing them,
and this helper surviving. Win uses victim side. Lead is seconds to the
first matching turn sample, discharge or damage, from the wound. Event
order is tick level. One call per round, first threshold crossing and
highest confidence helper, per endpoint and threshold.

Side restricts descriptive checks to a single estimated current gun
sector 30..150 degrees from initial aim. Same and Opposite are the first
sharp turn toward that side and away. Still requires <10 degrees of
yaw change over -16..0 and -8..0. Fresh also requires no other gun
report during -31..-8. Same-side turns can reflect already intended
paths. Sequence checks compare with turn side during -32..0 sampled at
-16,-8,0 and +16,+24,+32. Pair requires a comparable off-axis
bearing to the same reported direction at both starts. Neither interval can establish a reaction to a particular cue.

Exploratory onset checks. Initial requires an off-axis report exactly at
impact, no nearby gun discharge on -31..-1 even if masked, and no
sampled helper screen at -32,-16,-8,0. Cold also requires <3 degrees
yaw drift to the decision from each of -16,-8,-1. Alone excludes any
other player stepping within nominal hearing radius over the same full
32 ticks. Concordant uses the true wound shooter bearing only as a
diagnostic. It is not an inference-time filter. Flip randomly mirrors
half of reports, unlike the deterministic and partly reversible Shift.

Hurdle models turn side only on actual turners in the outer training
fold and uses the Unsigned chance of any turn. Blind and Hush repeat
without either fresh gun side or fresh step side respectively. Chain
fits an additive function of actual turn sign and friendly engagement
features within training. At test it averages over Hurdle, Uncued over
Blind and Swapped exchanges Hurdle's two sign masses. These forecast
whether directional gains propagate to support. Contrast uses one
helper pair per wound where reports point in opposite directions relative
to the two players' own yaw, taking the nearest to the wounded teammate
for each side. Score mean squared error for half the difference in yaw
turn signs, with zero for no turn. Response rows give confidence intervals
for this net alignment. Both helpers share the clock and the wound, but
other circumstances such as cover and distance can still differ.
Observe rows count actual downstream events in each retrospective group.
Hit_after specifically requires a hit later than the indicated event.
Before includes cases with no subsequent shot at all.
The gun indicators are emission proxies, not audio playback.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, dist, eye, norm
from feldsparcue16 import body, build, dataset, geometry
from garnetcue16 import stats
from history16 import OUT
from peonycue16 import slot
from varisciteview16 import ridge


def wrap(q):
    return (q + 180) % 360 - 180


def load():
    data = dataset()
    t = build(data, 0)
    g, j = t["g"], t["person"]
    idx = np.arange(len(t["r"]))
    f = t["frame"].iloc[g].reset_index(drop=True)
    with np.load(OUT / "refugegrid-local.npz") as a:
        keys = ["r", "tick", "i", "j"]
        e = pd.MultiIndex.from_arrays([a[k] for k in keys]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ["r", "tick", "k", "v"]])
        )
        assert e.min() >= 0
        x = a["x"][e]
        off = a["off"]
    with np.load(OUT / "salalbank-local.npz") as a:
        q = np.searchsorted(a["e"], e)
        np.testing.assert_array_equal(a["e"][q], e)
        geo = a["geom"][q, :4, :5, 5:, 3].astype(bool)
        signal = a["signal"][q, :, :4, 4:]
    screen = geo.any(-1)
    p = x[g, :, j]
    current = off.searchsorted(0)
    np.testing.assert_array_equal(t["track"][:, -1], p[:, current])
    ok = (t["size"][g] >= 2) & (t["now"][:, 6] == 0) & (t["now"][:, 4:6].sum(1) == 0) & ~screen[g, 3, j % 5]
    raw = data[-1]
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    count = hi - lo
    u = np.repeat(idx, count)
    ix = np.arange(len(u)) + (lo - count.cumsum() + count)[u]
    lag = raw[ix, 1] - t["tick"][u]
    keep = (lag >= -31) & (lag <= 128)
    u, lag = u[keep], lag[keep]
    i, k, gun, kind, val = raw[ix[keep], 2:].T
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    step = (kind == 3) & (i >= 0)
    opposing = (i >= 0) & (k >= 0) & (i // 5 != k // 5) & (gun == 1)

    def first(a, v):
        m = a & (lag > 0)
        out = np.full((len(idx), 10), 999)
        np.minimum.at(out, (u[m], v[m]), lag[m])
        return out

    shot = first(fire, i)[g, j]
    lost = first((kind == 1) & (k >= 0), k)[g, j]
    hit = first(opposing & (kind == 0) & (val > 0) & (k == t["k"][u]), i)[g, j]
    killed = first(opposing & (kind == 1) & (k == t["k"][u]), i)[g, j]
    won = t["win"][g]
    victim_fell = first(opposing & (kind == 1) & (i == t["k"][u]), k)[g, t["v"][g]]
    trade = (killed < 999) & (victim_fell < killed) & (lost > 128)
    tick = off.searchsorted([8, 16, 24, 32])
    yaw = p[:, current, 3]
    delta = wrap(p[:, tick, 3] - yaw[:, None])
    alive = (p[:, tick, 5] > 0) & (lost[:, None] > off[tick])
    sharp = (abs(delta) >= 25) & alive
    lead = np.where(sharp, off[tick], 999).min(1)
    turn = delta[np.arange(len(j)), sharp.argmax(1)] * (lead <= 32)
    target = wrap(angle(x[g, current, t["k"][g], :2] - p[:, current, :2]) - yaw)
    end = dist(turn, target)
    toward = (end <= 30) & (abs(target) - end >= 20) & (lead <= 32)
    before = np.maximum(current, off.searchsorted(shot) - 1)
    pointed = (shot <= 64) & (dist(p[np.arange(len(j)), before, 3], yaw + target) <= 20)
    y = dict(
        plus=turn > 0,
        minus=turn < 0,
        toward=toward,
        pointed=pointed,
        hit=hit < 999,
        clean=(hit < 999) & (lost > 128),
        trade=trade,
        win=won,
    )
    c = dict(
        victim_fell=victim_fell,
        f=f,
        p=p,
        off=off,
        yaw=yaw,
        j=j,
        g=g,
        ok=ok,
        seen=screen,
        lead=lead,
        turn=turn,
        target=target,
        shot=shot,
        hit=hit,
        killed=killed,
        lost=lost,
        y=y,
    )
    # Derive anonymous sectors only through injury.
    use = (fire | step) & (lag <= 0)
    row = u[use]
    size = t["size"][row]
    z = np.repeat(np.arange(len(row)), size)
    listener = t["begin"][row[z]] + np.arange(len(z)) - (size.cumsum() - size)[z]
    source = i[use][z]
    pulse = lag[use][z]
    channel = fire[use][z].astype(int)
    win = -pulse // 8
    r = g[listener]
    right = off.searchsorted(pulse)
    left = right - 1
    factor = ((pulse - off[left]) / (off[right] - off[left]))[:, None]

    def pos(actor):
        return x[r, left, actor, :3] * (1 - factor) + x[r, right, actor, :3] * factor

    delta = pos(source) - pos(j[listener])
    inside = (norm(delta) <= np.where(channel, 2000, 1100)) & (j[listener] != source)
    tag = listener * 8 + channel * 4 + win
    mask = np.bincount(tag[inside & (j[listener] // 5 == source // 5)], minlength=8 * len(g)) > 0
    good = inside & ~mask[tag]
    direction = ((angle(delta) - yaw[listener] + 15) // 30).astype(int) % 12
    reports = np.zeros((len(g), 2, 4, 12), bool)
    reports[listener[good], channel[good], win[good], direction[good]] = True
    np.testing.assert_array_equal(reports.any(3), signal[g, j % 5, ::-1].transpose(0, 2, 1))
    c["audio"] = reports

    # A stricter onset test. No simulated source within the assumed gun
    # radius in the preceding 31 ticks, regardless of friendly masking.
    def present(ok):
        return np.bincount(listener[ok], minlength=len(g)) > 0

    c["initial"] = present(inside & (channel == 1) & (pulse == 0)) & ~present(inside & (channel == 1) & (pulse < 0))
    c["silent"] = ~present(inside & (channel == 0) & (pulse <= 0))
    c["clear"] = ~screen[g, :, j % 5].any(1)
    print(len(g), ok.sum(), {k: int(v[ok].sum()) for k, v in y.items()}, flush=True)
    return t, c


A = wrap(np.arange(12) * 30)


def sine(a):
    return np.sin(np.deg2rad(a))


def cosine(a):
    return np.cos(np.deg2rad(a))


def base(t, c):
    x = c["p"]
    g = c["g"]
    j = c["j"]
    n = len(g)
    yaw = c["yaw"]
    here = x[:, 5]
    ally = t["anchor"][g]
    past = x[:, 2]
    delta = eye(ally) - eye(here)
    near = np.exp(-norm(delta) / 650)
    rel = wrap(angle(delta) - yaw)
    drift = here[:, :2] - past[:, :2]
    stride = norm(drift) / 60
    velocity = wrap(angle(drift) - yaw)
    lateral = sine(velocity) * stride
    turn8 = wrap(yaw - x[:, 3, 3])
    turn = wrap(yaw - past[:, 3])
    still = (abs(turn) < 10) & (abs(turn8) < 10)
    a = c["seen"]
    peer = a[g, 3].sum(1)
    front = a[g, 3, t["v"][g] % 5]
    same = cosine(ally[:, 3] - yaw)
    shift = wrap(ally[:, 3] - t["injured"][g, 1, 3])
    motion = [
        np.ones(n),
        t["size"][g],
        t["other"][g],
        t["side"][g],
        t["clock"][g] / 100,
        body(here, past, t["now"]),
        body(ally, t["injured"][g, 1], t["victim"][g]),
        near,
        near * near,
        np.abs(delta[:, 2]) / 300,
        sine(rel),
        cosine(rel),
        near * sine(rel),
        near * cosine(rel),
        same,
        sine(ally[:, 3] - yaw),
        sine(shift),
        near * same,
        stride,
        lateral,
        cosine(velocity) * stride,
        sine(velocity) * near * stride,
        sine(rel) * stride,
        (norm(eye(ally) - eye(past)) - norm(delta)) / 60,
    ]
    for k in [1, 3, 4]:
        q = wrap(yaw - x[:, k, 3])
        motion.extend(
            [
                sine(q),
                np.clip(q / 20, -1, 1),
                abs(q).clip(max=45) / 45,
                np.clip(q / 4, -1, 1),
                np.clip(q / 1, -1, 1),
                norm(eye(x[:, k]) - eye(here)) / 60,
            ]
        )
    probes, prior, access = geometry(t)
    aim = probes[g] - eye(here)[:, None]
    y = wrap(angle(aim) - yaw[:, None])
    mag = np.exp(-dist(angle(probes - eye(t["anchor"])[:, None]), t["anchor"][:, 3, None]) / 22)
    weight = (prior * 0.8 + 0.2) * mag
    weight /= weight.sum(1, keepdims=True)
    b = weight[g]
    signal = access * b
    for m in [b, signal]:
        motion.extend(
            [
                m.sum(1),
                (m * sine(y)).sum(1),
                (m * cosine(y)).sum(1),
                (m * np.exp(-abs(y) / 20)).sum(1),
                (m * (np.abs(y) > 30)).sum(1),
                (m * np.exp(-norm(aim) / 800)).sum(1),
            ]
        )
    motion.extend([(signal * near[:, None] * sine(y)).sum(1), signal.max(1)])
    screens = np.c_[
        a[g, :3, j % 5],
        a[g, :3].sum(2),
        peer,
        front,
        front * near,
        front * same,
        peer * near,
        front * sine(rel),
        front * (b * sine(y)).sum(1),
    ]
    c.update(still=still, turn8=turn8, turn16=turn, rel=rel, near=near, front=front)
    return (
        np.column_stack(motion),
        screens,
        dict(lateral=lateral, near=near, rel=rel, turn=turn, turn8=turn8, front=front, access=signal, spread=b, y=y),
    )


def unsigned(r):
    a = abs(A)
    return np.column_stack(
        [r.sum(1), r.any(1), r[:, 0], r[:, 6], *[(r[:, a == q]).any(1) for q in (30, 60, 90, 120, 150)]]
    )


def bearing(r, h):
    return np.column_stack(
        [*(r[:, i].astype(int) - r[:, -i] for i in range(1, 6)), (r * sine(A)).sum(1), (r * sine(A)).sum(1) * h["near"]]
    )


def condition(r, h):
    # Relative yaw evidence and alignment with plausible firing lanes.
    a = sine(A)
    cue = (r * a).sum(1)
    turn = np.clip(h["turn"] / 15, -1, 1)
    shift = np.clip(h["turn8"] / 10, -1, 1)
    near = h["near"]
    front = h["front"]
    flow = h["lateral"]
    direction = h["rel"]
    offset = dist(A[None, None, :], h["y"][:, :, None])
    agreement = (np.exp(-offset / 24) * r[:, None]).max(2)
    line = agreement * h["access"]
    facing = agreement * h["spread"]
    q = (r * np.exp(-dist(A, direction[:, None]) / 30)).max(1)
    u = (line * sine(h["y"])).sum(1)
    return np.c_[
        bearing(r, h),
        cue * front,
        cue * near * front,
        cue * shift,
        cue * turn,
        cue * flow,
        cue * (abs(shift) < 0.25),
        cue * abs(turn),
        cue * abs(flow),
        cue * abs(shift),
        cue * abs(sine(direction)),
        q,
        q * cue,
        q * near,
        q * near * cue,
        line.sum(1),
        line.max(1),
        facing.sum(1),
        u,
        u * front,
        u * near,
        near * line.sum(1),
        front * line.sum(1),
    ]


def models(t, c):
    motion, screen, h = base(t, c)
    r = c["audio"]
    gun = r[:, 1, 0]
    step = r[:, 0, 0]
    history = []
    for k in [0, 1]:
        for z in (r[:, k, 1], r[:, k, 2:].any(1)):
            history.extend([unsigned(z), bearing(z, h)])
    arena = np.c_[motion, screen]
    aud = gun.any(1)
    past = np.column_stack(
        [arena, *history, unsigned(step), unsigned(gun), h["near"] * aud, h["near"] * h["front"] * aud]
    )
    un = np.c_[past, bearing(step, h)]
    sound = condition(gun, h)
    full = np.c_[un, sound]
    q = np.zeros_like(gun)
    q[np.arange(len(q)), ((c["target"] + 15) // 30).astype(int) % 12] = True
    permutation = np.random.default_rng(16).integers(0, 2, len(gun)).astype(bool)
    scrambled = np.where(permutation[:, None], gun[:, (-np.arange(12)) % 12], gun)
    features = dict(
        motion=motion,
        arena=arena,
        unsigned=un,
        signed=full,
        simple=np.c_[un, bearing(gun, h)],
        no_step=np.c_[past, sound],
        flip=np.c_[un, condition(scrambled, h)],
        shift=np.c_[un, condition(np.roll(gun, 3, axis=1), h)],
        old=np.c_[un, condition(r[:, 1, 1], h)],
        peer=np.c_[un, condition(gun[t["wrong"]] & gun.any(1)[:, None], h)],
        oracle=np.c_[full, condition(q, h), unsigned(q)],
    )
    y = np.column_stack(list(c["y"].values())).astype(float)
    result = {}
    for name, z in features.items():
        assert np.isfinite(z).all()
        fitted = ridge(z, y, c["ok"], t["group"][c["g"]], t["folds"], 65, True)
        for s, p in fitted.items():
            p = p.clip(0, 1)
            p[:, :2] /= np.maximum(1, p[:, :2].sum(1, keepdims=True))
            result[s, name] = p
    # Forecast activity and orientation separately. Only training rows
    # with an actual sharp turn enter the direction-specific regressor.
    for name, z in [("hurdle", full), ("blind", un), ("hush", features["no_step"])]:
        signs = ridge(z, y[:, 0:1], c["ok"] & (c["turn"] != 0), t["group"][c["g"]], t["folds"], 45, True)
        for s, prob in signs.items():
            pos = prob.clip(0, 1)
            joint = result[s, "unsigned"].copy()
            joint[:, :2] = joint[:, :2].sum(1, keepdims=True) * np.c_[pos, 1 - pos]
            result[s, name] = joint
    # Estimate the contribution of the two possible turns relative
    # to no turn on training clocks. Additive branches are marginalized
    # with forecasts, never realized turns, on every held clock.
    cue = (sine(A) * gun).sum(1)
    support = np.c_[
        np.ones(len(gun)),
        cue,
        h["near"],
        cue * h["near"],
        cosine(h["rel"]),
        sine(h["rel"]),
        h["access"].sum(1),
        (h["access"] * sine(h["y"])).sum(1),
        h["front"],
        cue * h["front"],
    ]
    plus = support * y[:, 0, None]
    minus = support * y[:, 1, None]
    delta = np.c_[plus, minus]
    lift = np.c_[full, delta]
    eligible = np.flatnonzero(c["ok"])
    group = t["group"][c["g"]]
    slices = [eligible[group[eligible] == i] for i in range(group.max() + 1)]
    xx = np.stack([lift[p].T @ lift[p] for p in slices])
    xy = np.stack([lift[p].T @ y[p] for p in slices])
    reg = np.eye(lift.shape[1]) * 65
    reg[0, 0] = 0
    for s, folds in t["folds"].items():
        for name in ("chain", "uncued", "swapped"):
            result[s, name] = result[s, "signed"].copy()
        for train, test in folds:
            beta = np.linalg.solve(xx[train].sum(0) + reg, xy[train].sum(0))[:, 2:]
            take = test[group]
            value = full[take] @ beta[: len(full.T)]
            d = support.shape[1]
            first = support[take] @ beta[-d * 2 : -d]
            second = support[take] @ beta[-d:]
            for name, src in [("chain", "hurdle"), ("uncued", "blind"), ("swapped", "hurdle")]:
                a, b = result[s, src][take, :2].T
                if name == "swapped":
                    a, b = b, a
                result[s, name][take, 2:] = (value + first * a[:, None] + second * b[:, None]).clip(0, 1)
    print("models", full.shape, flush=True)
    return result


def context(c):
    reports = c["audio"][:, 1]
    recent = reports[:, 0]
    side = recent.sum(1) == 1
    angle0 = A[recent.argmax(1)]
    side &= (abs(angle0) >= 30) & (abs(angle0) <= 150)
    agree = angle0 * c["turn"] > 0
    still = c["still"]
    fresh = still & ~reports[:, 1:].any((1, 2))
    concord = dist(angle0, c["target"]) <= 20
    zero = np.max(dist(c["p"][:, [2, 3, 4], 3], c["yaw"][:, None]), axis=1) < 3
    initial = side & c["initial"] & c["clear"]
    masks = dict(
        cold=initial & zero,
        initial=initial,
        alone=initial & zero & c["silent"],
        all=c["ok"],
        heard=recent.any(1),
        side=side,
        still=side & still,
        fresh=side & fresh,
        concordant=side & concord,
        unrelated=side & ~concord,
        new=side & ~reports[:, 1:].any((1, 2)),
        seen=side & c["front"],
        unseen=side & ~c["front"],
    )
    c.update(sign=angle0, same=agree, mask={k: v & c["ok"] for k, v in masks.items()})
    print("masks", {k: int(v.sum()) for k, v in c["mask"].items()}, flush=True)


def score(c, b, rows):
    def outcomes(y, p):
        if y.ndim == 2:
            return ((y - p) ** 2).sum(1), p[:, :2].sum(1), y[:, :2].sum(1)
        return (p - y) ** 2, p, y

    def items(a):
        val = {"turn": np.c_[a[:, :2], 1 - a[:, :2].sum(1)], "swing": a[:, :2].sum(1)}
        val["same"] = np.where(c["sign"] > 0, a[:, 0], a[:, 1])
        val.update(dict(zip(list(c["y"])[2:], a[:, 2:].T, strict=True)))
        return val

    actual = items(np.column_stack(list(c["y"].values())).astype(float))
    pairs = [
        ("signed", k) for k in ["unsigned", "arena", "motion", "simple", "peer", "shift", "old", "no_step", "flip"]
    ]
    pairs += [("oracle", "signed"), ("unsigned", "arena"), ("arena", "motion")]
    pairs += [
        ("hurdle", "signed"),
        ("hurdle", "blind"),
        ("hush", "hurdle"),
        ("hurdle", "unsigned"),
        ("chain", "signed"),
        ("chain", "uncued"),
        ("chain", "swapped"),
    ]
    for split in ("strict", "teams", "maps"):
        for model, ref in pairs:
            forecast = items(b[split, model])
            control = items(b[split, ref])
            for task, y in actual.items():
                if model == "chain" and task not in ("trade", "hit", "clean", "win", "toward", "pointed"):
                    continue
                if model in ("hurdle", "hush") and task not in ("turn", "same"):
                    continue
                if (
                    split != "strict"
                    and model == "signed"
                    and ref not in ("unsigned", "motion", "peer", "shift", "old", "flip")
                ):
                    continue
                m0 = "side" if task == "same" else "all"
                groups = [m0]
                if (model, ref) == ("signed", "unsigned") and task in ("turn", "same", "toward", "hit", "trade"):
                    groups = (
                        ["side", "still", "fresh", "cold", "initial"]
                        if task == "same"
                        else ["all", "side", "fresh", "cold", "initial"]
                    )
                    if split == "strict" and task in ("turn", "same"):
                        groups.extend(["new", "seen", "unseen", "concordant", "unrelated"])
                loss, p, evt = outcomes(y, forecast[task])
                old, q, _ = outcomes(y, control[task])
                for name in groups:
                    m = c["mask"][name]
                    gain = (old - loss)[m]
                    rows.append(
                        dict(
                            scope=name,
                            model=model,
                            ref=ref,
                            task=task,
                            split=split,
                            n=m.sum(),
                            events=evt[m].sum(),
                            expected=p[m].sum(),
                            prior=q[m].sum(),
                            score=loss[m].mean(),
                            old=old[m].mean(),
                            gain=gain.mean(),
                            **stats(c["f"].iloc[m], gain),
                        )
                    )
    scorecalls(c, b, rows)


def compare(c, rows, b):
    # Reported angle and first signed motion relative to allied injury.
    sign = c["sign"]
    t = c["turn"]
    f = c["lead"]
    y = c["y"]
    q = b["strict", "signed"]
    p = np.where(sign > 0, q[:, 0], q[:, 1])
    for name, m in c["mask"].items():
        if name in ("all", "heard"):
            continue
        obs = m & (t != 0)
        mnet = np.sign(sign * t)
        for label, a in (("any", m), ("same", m & c["same"]), ("opposite", obs & ~c["same"]), ("none", m & ~obs)):
            if label != "any" and name not in ("side", "still", "fresh", "cold", "initial"):
                continue
            if not a.any():
                continue
            rows.append(
                dict(
                    scope=name,
                    task="observe",
                    model=label,
                    split="strict",
                    n=a.sum(),
                    events=c["same"][a].sum(),
                    opposite=((mnet < 0) & a).sum(),
                    expected=p[a].sum(),
                    gain=mnet[a].mean(),
                    toward=y["toward"][a].sum(),
                    pointed=y["pointed"][a].sum(),
                    trade=y["trade"][a].sum(),
                    clean=y["clean"][a].sum(),
                    hit=y["hit"][a].sum(),
                    won=y["win"][a].sum(),
                    before=((f < c["shot"]) & (f <= 32) & a).sum(),
                    hit_after=((f < c["hit"]) & (c["hit"] <= 128) & a).sum(),
                    **stats(c["f"].iloc[a], mnet[a]),
                )
            )
        for k in (8, 16, 24, 32):
            act = m & (f == k)
            rows.append(
                dict(
                    scope=name,
                    task="onset",
                    model=str(k),
                    n=m.sum(),
                    events=(act & c["same"]).sum(),
                    opposite=(act & ~c["same"]).sum(),
                    toward=(act & y["toward"]).sum(),
                    trade=(act & y["trade"]).sum(),
                    before=(act & (f < c["shot"])).sum(),
                    hit_after=(act & (f < c["hit"]) & y["hit"]).sum(),
                )
            )

    def nears(a, ids):
        start = c["p"][:, a, 3]
        diff = wrap(c["p"][:, ids, 3] - start[:, None])
        sharp = (abs(diff) >= 25) & (c["p"][:, ids, 5] > 0)
        shift = diff[np.arange(len(a0)), sharp.argmax(1)] * sharp.any(1)
        relative = wrap(c["yaw"] + sign - start)
        return np.sign(relative * shift), relative

    a0 = c["mask"]["side"]
    old, pre = nears(1, [2, 3, 5])
    now, _ = nears(5, [7, 8, 9])
    pair = a0 & (abs(pre) >= 30) & (abs(pre) <= 150) & (pre * sign > 0) & (c["p"][:, [1, 2, 3], 5] > 0).all(1)
    for name, m in [
        ("pair", pair),
        ("pair_new", pair & c["mask"]["new"]),
        ("pair_seen", pair & c["front"]),
        ("pair_initial", pair & c["mask"]["initial"]),
    ]:
        delta = now[m] - old[m]
        rows.append(
            dict(
                scope=name,
                task="paired",
                model="net",
                n=m.sum(),
                prior=(old[m] > 0).sum(),
                opposite=(now[m] < 0).sum(),
                prior_away=(old[m] < 0).sum(),
                events=(now[m] > 0).sum(),
                score=now[m].mean(),
                old=old[m].mean(),
                gain=delta.mean(),
                **stats(c["f"].iloc[m], delta),
            )
        )


def scorecalls(c, b, rows):
    r = c["f"].index.to_numpy()
    for model in ("signed", "unsigned", "oracle", "motion", "hurdle", "blind", "chain"):
        p = b["strict", model]
        tasks = {
            "sign": (
                p[:, :2].max(1),
                c["turn"] * np.where(p[:, 0] > p[:, 1], 1, -1) > 0,
                c["lead"],
                [0.3, 0.4, 0.5],
                c["ok"],
            ),
            "same": (
                np.where(c["sign"] > 0, p[:, 0], p[:, 1]),
                c["same"],
                c["lead"],
                [0.2, 0.3, 0.4],
                c["mask"]["side"],
            ),
        }
        for k, lag, cuts in [
            ("toward", "lead", [0.1, 0.2]),
            ("pointed", "shot", [0.2, 0.3]),
            ("hit", "hit", [0.2, 0.3]),
            ("trade", "killed", [0.1, 0.15]),
        ]:
            tasks[k] = p[:, list(c["y"]).index(k)], c["y"][k], c[lag], cuts, c["ok"]
        for task, (f, y, lead, cuts, ok) in tasks.items():
            if (model == "chain") and task in ("sign", "same"):
                continue
            if (model in ("hurdle", "blind")) and task not in ("sign", "same"):
                continue
            for cutoff in cuts:
                chosen = np.lexsort((r, -f, c["tick"], c["r"]))
                chosen = chosen[ok[chosen] & (f[chosen] >= cutoff)]
                taken = chosen[np.unique(c["r"][chosen], return_index=True)[1]]
                if not len(taken):
                    continue
                good = taken[y[taken]]
                lag = lead[good]
                rows.append(
                    dict(
                        scope="call",
                        cut=cutoff,
                        task=task,
                        model=model,
                        split="strict",
                        n=len(taken),
                        events=len(good),
                        expected=f[taken].sum(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        before=(lag < c["shot"][good]).sum(),
                        hit_after=((lag < c["hit"][good]) & (c["hit"][good] <= 128)).sum(),
                        toward=c["y"]["toward"][good].sum(),
                        pointed=c["y"]["pointed"][good].sum(),
                        trade=c["y"]["trade"][good].sum(),
                        clean=c["y"]["clean"][good].sum(),
                    )
                )


def pairs(t, c, b, rows):
    # One plus/minus pair per wound, held fixed across all models.
    for scope in ("side", "initial", "cold"):

        def choose(side, scope=scope):
            ok = c["mask"][scope] & (c["sign"] * side > 0)
            ids = np.flatnonzero(ok)
            ordered = ids[np.argsort(-c["near"][ids], kind="stable")]
            group, first = np.unique(c["g"][ordered], return_index=True)
            choice = np.full(len(t["r"]), -1)
            choice[group] = ordered[first]
            return choice

        a = choose(1)
        d = choose(-1)
        take = (a >= 0) & (d >= 0)
        a, d = a[take], d[take]
        if not len(a):
            continue
        f = t["frame"].iloc[take]
        actual = np.sign(c["turn"])

        def net(x, a=a, d=d):
            return (x[a] - x[d]) / 2

        y = net(actual)
        n = len(y)
        info = dict(scope=scope, n=n, events=(y > 0).sum(), opposite=(y < 0).sum(), both=(y == 1).sum())
        rows.append(dict(**info, task="response", model="contrast", gain=y.mean(), **stats(f, y)))
        for split in t["folds"]:

            def prediction(name, split=split):
                p = b[split, name]
                return net(p[:, 0] - p[:, 1])

            p = prediction("signed")
            for ref in ("unsigned", "flip", "peer", "motion", "old"):
                old = (prediction(ref) - y) ** 2
                loss = (p - y) ** 2
                rows.append(
                    dict(
                        **info,
                        split=split,
                        task="contrast",
                        model="signed",
                        ref=ref,
                        old=old.mean(),
                        score=loss.mean(),
                        gain=(old - loss).mean(),
                        **stats(f, old - loss),
                    )
                )


def evidence(t, c, b):
    def prob(k):
        p = b["strict", k]
        return np.where(c["sign"] > 0, p[:, 0], p[:, 1])

    old = prob("unsigned")
    p = prob("signed")
    y = c["y"]
    for label, m in [
        ("cold", c["mask"]["cold"] & c["same"] & y["clean"] & (c["lead"] >= 16)),
        ("delayed", c["mask"]["initial"] & c["same"] & y["trade"] & (c["lead"] >= 16)),
        ("coldmiss", c["mask"]["cold"] & ~c["same"]),
        ("trade", c["same"] & y["trade"] & (c["lead"] < c["shot"])),
        ("clean", c["same"] & y["clean"] & c["mask"]["fresh"]),
        ("miss", ~c["same"]),
        ("other", c["same"] & ~y["toward"] & ~y["hit"]),
        ("opposite", ~c["same"] & y["trade"]),
    ]:
        ids = np.where(m & c["mask"]["side"])[0]
        if not len(ids):
            continue
        k = ids[np.argmax((p - 0.5 * old)[ids])]
        g = c["g"][k]
        frame = c["f"].iloc[k]
        print(
            label,
            frame.demo,
            frame["round"],
            c["r"][k],
            c["tick"][k],
            "victim shooter helper",
            slot(t["v"][g]),
            slot(t["k"][g]),
            slot(c["j"][k]),
            "p",
            np.round([old[k], p[k]], 3),
            "cue and target",
            np.round([c["sign"][k], c["target"][k]]),
            "pose -32 to +32",
            np.round(c["p"][k, 1:10, 3]),
            "lead fired hit killed died victim-fell",
            [int(c[q][k]) for q in ("lead", "shot", "hit", "killed", "lost")],
            c["victim_fell"][k],
            "won",
            y["win"][k],
            flush=True,
        )


def main():
    t, c = load()
    c["r"] = t["r"][c["g"]]
    c["tick"] = t["tick"][c["g"]]
    b = models(t, c)
    context(c)
    rows = []
    score(c, b, rows)
    compare(c, rows, b)
    pairs(t, c, b, rows)
    evidence(t, c, b)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "labradoritecue.csv", index=False, float_format="%.10g")
    keep = (df.task == "turn") & (df.scope == "all") & (df.split == "strict")
    print(
        df.loc[keep, ["task", "model", "ref", "n", "events", "old", "score", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
