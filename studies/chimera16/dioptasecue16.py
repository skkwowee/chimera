"""Dioptase. Can one player hurt another before the other fires?

Spectator development only. Monazite preplant pauses with at least two
alive each side and 64 ticks free of gunfire or opposing HP. Keep all
living opposing T-CT pairs at most 1100 units apart at the read. Require
a full second of lead until the first global gunshot or opposing HP.
The first positive opposing gun damage involving either member within
192 ticks must occur between these two, unambiguously. A free first
hit additionally requires that the recipient has not discharged a gun
anywhere by the hit tick since this read. This includes lethal hits.
Earlier, contested, unrelated, tied or missing events count as none.
No filtering for future activity, survival or length of round.

Primary fixed in advance. Strict three-state Brier on all pairs: T
hits first before CT can fire, CT hits first before T can fire, none.
Use one common prospective probability of a lead-qualified mutual
meeting. Compare conditional direction and head start from recent
steps (Reports) against Geometry, with observed motion and detailed
exposure, aim and weapon controls. A step is neither proof of hearing
nor proof of who or what a player aimed at.

All opportunities count equally. Distinct directed ties are null.
Clocks can share players and rounds. Forecast the encounter using
only pose, wall/smoke paths, equipment, motion and roster features.
Average two factorizations. First predict quiet through +31, then
through +63 conditional on the first gate, then encounter conditional
on both. Also predict any encounter times quiet given encounter.
Conditional direction fits use training meetings only. Integrate
with the same forecast encounter mass on every held opportunity.
Met reports conditional diagnostics, never a prospective score.
Ridge 30 for occurrence and 55 for outcomes. Clip probabilities and
shrink directional sums over one. Strict excludes teams, event and
map. Teams allows maps, Maps excludes map. Bootstrap whole series
holding estimates fixed. Positive gains reduce summed Brier.
Additional contrasts exploratory with no multiplicity adjustment.

First is either direction of initial damage. Free requires the target
still quiet, Held its complement given a meeting. Severe requires
>=40 actual HP removed on that first tick from Costhurt, which
subtracts overkill. Safe requires survival of initial shooter,
Convert also killing the opponent via gun, Clean_kill also Free.
Won requires the first hitter's side winning. Death and survival
through +320 or earlier round end.

Reports uses a given opponent's recorded steps from -63 through 0
within 1100 units at interpolated 8 Hz poses. Ignore self. Suppress
eight-tick bins where another friendly is in range and also steps.
Prior moves reports 64 ticks earlier. Other substitutes a different
live opponent, Public any nearby opponent, Unmasked drops friendly
masking, Source ignores distance and masking. Pace replaces reports
with moving >=18 units over an eight-tick step. Cadence includes two
seconds of such movement. History adds Prior. Together combines
History with Cadence. Identity adds raw emission history to Cadence,
Joint also adds History. Reverse changes the motion extrapolation
only in the conditional head.

Descriptive Clean contrasts listener and emitter among one-way reports.
Sums and means include both sides of each fight, with listener first.
Stable has both or neither crossing fast-motion threshold in the
last second. Match has only the emitter doing so. Quick breaks the
global lead. Residual compares observed and predicted advantages for
the listener among actual qualifying meetings. Additional matched
contrasts compare one-way listeners to the reverse role or no reports
in either direction. Match exact cells for side, readiness difference,
aim advantage bin and distance band. Motion adds both fast indicators
and Tight adds current motion. Weight cells by overlap, bootstrap
whole series. Reported gain is the first rate minus the second.

Alert rows take the top directed prediction at the first threshold
crossing per round. Listener also requires the predicted shooter as
the sole modeled listener. Suffix 100 is a retrospective equal-volume
threshold. Lead and damage are medians in seconds on correct calls
to first action anywhere and pair HP respectively. Quick means any
action too soon. Early also needs the correct pair event regardless
of predicted direction. Examples use 1-based slots and ticks at 64 Hz,
999 absent and 193 missing pair damage.
"""

import numpy as np
import pandas as pd
from bastnasiteview16 import wrap
from costhurt16 import family
from garnetcue16 import stats
from history16 import OUT
from monazitecue16 import load
from onyxcue16 import alerts
from peonycue16 import slot
from varisciteview16 import ridge


def data():
    u, f = load()
    # One direction per pair, T as first endpoint. Behaviors of both
    # players are measured separately. No use of the chosen K or M.
    a, j = np.where(f["state"][:, :25, 0] >= np.exp(-1100 / 900))
    k = 2 * a
    i = j // 5
    b = j % 5 + 5
    q = np.arange(len(a))
    s = np.c_[i, b]
    z = s[:, ::-1]
    link = s * 5 + z % 5
    assert f["valid"][a[:, None], link].all()
    # Require a unique directed edge at the first tick in this local
    # fight. Pellet multiplicity within an edge cannot change identity.
    time = u["damage"][::2]
    direct = time[a[:, None], link]
    lag = direct.min(1)
    any_edge = time.reshape(len(time), 10, 5)
    by = any_edge.min(2)
    taken = np.concatenate([any_edge[:, 5:].min(1), any_edge[:, :5].min(1)], 1)
    first = np.minimum(by, taken)
    many = (any_edge == first[:, :, None]).sum(2)
    many[:, :5] += (any_edge[:, 5:] == first[:, None, :5]).sum(1)
    many[:, 5:] += (any_edge[:, :5] == first[:, None, 5:]).sum(1)
    mutual = (lag <= 192) & (first[a[:, None], s] == lag[:, None]).all(1) & (many[a[:, None], s] == 1).all(1)
    actor = direct.argmin(1)
    lead = u["lead"][k]
    assert (lead[mutual] <= lag[mutual]).all()
    clean = mutual & (lead >= 64)
    shot = u["shot"][k[:, None], s]
    dead = u["death"][k[:, None], s]
    kill = u["kill"][k[:, None], s, z]
    free = shot[q, 1 - actor] > lag
    first_shot = np.minimum(shot.min(1), lag)
    ids = u["absolute"][::2]
    with np.load(OUT / "costhurt-local.npz") as h:
        ix = np.searchsorted(h["r"], ids)
        np.testing.assert_array_equal(h["r"][ix], ids)
        np.testing.assert_array_equal(h["time"][ix], time)
        removed = h["hp"][ix[a, None], link][q, actor]
        weapon = family(h["held"][ix])
        helmet = h["helmet"][ix]
    x = u["snap"][::2]
    mate = u["live"][::2]
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")[ids]
    for t in range(1, 17):
        blank = mate & (pos[:, t, :, 5] <= 0)
        pos[:, t][blank] = pos[:, t - 1][blank]
    assert (pos[a[:, None], -1, s, 5] > 0).all()
    w = u["win"][k]
    state = f["state"][a, j]
    assert np.all(np.linalg.norm(pos[a, -1, i, :3] - pos[a, -1, b, :3], axis=1) < 1100.1)
    print("counts", len(a), mutual.sum(), clean.sum(), (clean & free).sum(), flush=True)
    return dict(
        a=a,
        k=k,
        i=i,
        b=b,
        s=s,
        z=z,
        q=q,
        j=j,
        link=link,
        lead=lead,
        actor=actor,
        lag=lag,
        mutual=mutual,
        clean=clean,
        free=free,
        shot=shot,
        dead=dead,
        kill=kill,
        removed=removed,
        weapon=weapon,
        helmet=helmet,
        pos=pos,
        live=mate,
        x=x,
        group=u["group"][k],
        folds=u["folds"],
        r=u["r"][k],
        tick=u["tick"][k],
        start=u["tick"][::2],
        base=u["r"][::2],
        win=w,
        history=u["history"][k],
        pairlead=first_shot,
        frame=u["frame"].iloc[k].reset_index(drop=True),
        hidden=~state[:, 13:15].any(1),
        close=state[:, 0] >= np.exp(-550 / 900),
    ), f


def outcome(u):
    q, k = u["q"], u["actor"]
    mutual = u["mutual"]
    clean = u["clean"]
    free = u["free"]
    alive = u["dead"][q, k] > 320
    finish = u["kill"][q, k] <= 320
    win = u["win"] == (k == 0)
    flags = dict(
        free=clean & free,
        first=clean,
        held=clean & ~free,
        severe=clean & (u["removed"] >= 40),
        safe=clean & alive,
        convert=clean & finish & alive,
        clean_kill=clean & free & finish & alive,
        won=clean & win,
        personal=mutual & free & (u["pairlead"] >= 64),
        half=mutual & free & (u["lead"] >= 32),
        raw=mutual & free,
    )
    return {key: (np.eye(2)[k] * m[:, None]) for key, m in flags.items()}


def steps(u):
    # Listener and source are known in spectator features only. Bins
    # run oldest to newest and stop at the observation tick.
    pos = u["pos"]
    r, tick = u["base"], u["start"]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 5] == 3) & (ev[:, 2] >= 0)]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    n = hi - lo
    g = np.repeat(np.arange(len(n)), n)
    rows = np.arange(len(g)) + (lo - n.cumsum() + n)[g]
    dt = ev[rows, 1] - tick[g]
    use = (dt >= -127) & (dt <= 0)
    g, dt, src = g[use], dt[use], ev[rows[use], 2]
    frame = 16 + dt // 8
    ratio = ((dt % 8) / 8).astype("f")[:, None, None]
    p = pos[g, frame, :, :3] * (1 - ratio) + pos[g, np.minimum(frame + 1, 16), :, :3] * ratio
    vec = p[np.arange(len(src)), src, None] - p
    players = np.arange(10)
    near = (np.linalg.norm(vec, axis=2) <= 1100) & (src[:, None] != players)
    window = (dt + 127) // 8
    friend = src[:, None] // 5 == players // 5
    binid = (g * 16 + window)[:, None] * 10 + players
    blocked = np.bincount(binid[near & friend], minlength=len(n) * 160) > 0
    raw = np.zeros((len(n), 10, 10, 16), bool)
    heard = np.zeros_like(raw)
    for z, which in [(raw, near & ~friend), (heard, near & ~friend & ~blocked[binid])]:
        a, h = np.where(which)
        z[g[a], h, src[a], window[a]] = True
    same = np.zeros((len(n), 10, 16), bool)
    same[g, src, window] = True
    a = u["a"][:, None]
    p, t = u["s"], u["z"]
    # Control replaces the source with the next living opponent.
    allowed = (players // 5 == t[:, :, None] // 5) & (players != t[:, :, None]) & u["live"][u["a"], None, :]
    other = np.where(allowed, (players - t[:, :, None] - 1) % 10, 100).argmin(2)
    assert np.all(allowed[u["q"][:, None], np.arange(2), other])
    info = heard[a, p, t]
    side = heard[a, p, other]
    unknown = heard[a, p].any(2)
    u.update(
        heard=info[:, :, 8:].any(2),
        stepped=same[a, t, 8:].any(2),
        blind=raw[a, p, t, 8:].any(2),
        unknown=unknown[:, :, 8:].any(2),
    )
    return dict(
        reports=info[:, :, 8:],
        prior=info[:, :, :8],
        other=side[:, :, 8:],
        public=unknown[:, :, 8:],
        unmasked=raw[a, p, t, 8:],
        source=same[a, t, 8:],
        before=same[a, t, :8],
    )


def design(u, f, step):
    a, p, t = u["a"], u["s"], u["z"]
    row = a[:, None]
    s = f["state"][row, u["link"]]
    side = f["side"][row, u["link"]]
    h = f["cue"][row, u["link"]]
    g = f["x"][a, u["j"]]
    weapon = u["weapon"][row, p]
    one = np.ones_like(p)

    def bank(*cols):
        return np.stack(np.broadcast_arrays(*cols), axis=2).astype(float)

    def flatten(x):
        return x.reshape(len(a), -1)

    # Direction-specific information on competing fights involving
    # either player, omitting the nominated foe.
    enemy = np.arange(5) + 5 * (1 - p[:, :, None] // 5)
    valid = (enemy != t[:, :, None]) & u["live"][a[:, None, None], enemy]
    other_edge = p[:, :, None] * 5 + enemy % 5
    other_pair = np.minimum(p[:, :, None], enemy) * 5 + np.maximum(p[:, :, None], enemy) - 5
    alt = f["state"][a[:, None, None], other_edge]
    amb = f["x"][a[:, None, None], other_pair]

    def peak(arr):
        return np.where(valid, arr, 0).max(2)

    roster = bank(
        peak(alt[:, :, :, 0]),
        peak(alt[:, :, :, 2] * alt[:, :, :, 0]),
        peak(alt[:, :, :, 3] * alt[:, :, :, 0]),
        peak(alt[:, :, :, 9]),
        peak(alt[:, :, :, 10]),
        peak(amb[:, :, :, 2]),
        peak(amb[:, :, :, 4]),
    )
    # Interaction of weapon classes with present health and range.
    gear = bank(
        weapon == 1,
        (weapon == 3) | (weapon == 4),
        weapon >= 6,
        weapon == 0,
        u["helmet"][row, p],
        s[:, :, 0] * (weapon >= 6),
        s[:, :, 0] * (weapon == 1),
        s[:, :, 16] * s[:, :, 2],
        s[:, :, 18] < 0.4,
    )
    x = u["pos"]

    def direction(here):
        vec = x[row, here, t, :2] - x[row, here, p, :2]
        return np.degrees(np.arctan2(vec[:, :, 1], vec[:, :, 0]))

    desired = direction(-1)
    yaw = x[row, -1, p, 3]
    angle = wrap(desired - yaw)
    aim = np.exp(-np.abs(angle) / 12)
    broad = np.cos(np.deg2rad(angle))

    def old(when):
        return np.exp(-np.abs(wrap(direction(when) - x[row, when, p, 3])) / 12)

    old16, old32 = old(-3), old(-5)
    charge = np.deg2rad(desired)
    v = (x[row, -1, p, :2] - x[row, -3, p, :2]) / 62.5
    speed = np.linalg.norm(v, axis=2)
    close = v[:, :, 0] * np.cos(charge) + v[:, :, 1] * np.sin(charge)
    moving = speed.clip(0, 1)
    u.update(speed=moving, aim=aim, armed=(s[:, :, 16] > 0), align=np.abs(angle), near=s[:, 0, 0], lines=s[:, :, 9] > 0)
    static = np.concatenate(
        [
            s[:, :, [0, 2, 3, 4, 5, 7, 9, 10, 13, 15, 16, 18, 20, 22, 24, 26]],
            side[:, :, [0, 2, 4]],
            gear,
            h[:, :, 4:6],
            roster,
            bank(one, aim, broad, old32, np.abs(s[:, :, 0] * angle) / 180),
        ],
        axis=2,
    )

    def motion(sign):
        # Is the player's gaze held over the enemy's prospective
        # arrival, or will their own movement carry the line away?
        mv = v[:, ::-1] - v
        pos = x[row, -1, t, :2] - x[row, -1, p, :2]
        point = pos + sign * mv * 125
        ahead = np.degrees(np.arctan2(point[:, :, 1], point[:, :, 0]))
        moving_aim = np.exp(-np.abs(wrap(ahead - yaw)) / 12)
        idx = "forward" if sign == 1 else "reverse"
        open_path = f[idx][row, u["link"]]
        change = wrap(yaw - x[row, -3, p, 3])
        swing = np.exp(-np.abs(wrap(ahead - yaw - change.clip(-25, 25))) / 12)
        return bank(
            moving,
            close * sign,
            moving * aim,
            old16,
            aim - old16,
            aim * old16,
            np.abs(change) / 180,
            open_path[:, :, 0],
            open_path[:, :, 1],
            open_path[:, :, 5],
            open_path[:, :, 6],
            moving_aim,
            swing,
            moving_aim * open_path[:, :, 1],
            moving_aim * s[:, :, 16],
            old16 * open_path[:, :, 1],
        )

    shift = motion(1)

    def hearing(z):
        active = z.any(2)
        older = z[:, :, :4].any(2)
        fresh = z[:, :, 4:].any(2)
        only = active & ~active[:, ::-1]
        return bank(
            older,
            fresh,
            z[:, :, -2:].any(2),
            active,
            only,
            z.mean(2),
            active * aim,
            active * (aim - old16),
            active * moving,
            active * close,
        )

    # Longitudinal control. Sample the entire two-second movement
    # of each endpoint independently, omitting step messages.
    vpos = x[a[:, None, None], np.arange(17)[None, None, :], t[:, :, None], :2]
    stride = np.linalg.norm(np.diff(vpos, axis=2), axis=3)
    sprint = stride >= 18

    def flag(z):
        active = z.any(2)
        return bank(active, active & ~active[:, ::-1])

    extra = {k: hearing(v) for k, v in step.items()}
    extra["pace"] = hearing(sprint[:, :, 8:])
    extra["cadence"] = np.concatenate(
        [
            extra["pace"],
            hearing(sprint[:, :, :8]),
            bank(
                stride[:, :, 8:].mean(2) / 30,
                stride[:, :, :8].mean(2) / 30,
                (stride[:, :, 8:] >= 22).any(2),
                (stride[:, :, 8:] <= 3).all(2),
                (stride[:, :, 8:].min(2) < 6) & (stride[:, :, 8:].max(2) > 18),
            ),
        ],
        axis=2,
    )
    extra["history"] = np.concatenate([extra["reports"], extra["prior"]], axis=2)
    extra["together"] = np.concatenate([extra["history"], extra["cadence"]], axis=2)
    extra["identity"] = np.concatenate([extra["source"], extra["before"], extra["cadence"]], axis=2)
    extra["joint"] = np.concatenate([extra["identity"], extra["history"]], axis=2)
    extra["compact"] = np.concatenate([flag(step["reports"]), flag(step["prior"])], axis=2)
    u.update(fast=sprint[:, :, 8:].any(2), old=step["prior"].any(2), velocity=stride[:, :, 8:].mean(2))
    # Compact pressure controls for encounter and timing probabilities.
    hot = f["x"][:, :, 4].max(1)[a]
    broadest = f["state"][:, :25, 9:11].max((1, 2))[a]
    seen = s[:, :, 9].max(1)
    side_angle = s[:, :, 2].max(1)
    body = np.c_[
        np.ones(len(a)),
        u["frame"].seconds.to_numpy() / 100,
        u["live"][a].sum(1),
        hot,
        broadest,
        hot * g[:, 4],
        g,
        s[:, 0, 0:2],
        seen,
        side_angle,
        seen * side_angle,
        np.log1p(30 * g[:, 4]),
        np.log1p(30 * g[:, 2]),
        np.log1p(30 * side_angle),
        g[:, 2] * side_angle,
        g[:, 2] * s[:, 0, 0],
        g[:, 4] * s[:, 0, 0],
        flatten(s[:, :, [2, 5, 7, 9, 13, 15, 16, 20, 22, 24]]),
        flatten(side[:, :, [1, 2, 4, 6]]),
        flatten(roster),
        flatten(shift[:, :, [0, 1, 5, 7, 8, 11, 13]]),
        flatten(h[:, :, 4:6]),
    ]

    # Role models use sums and signed differences rather than treating
    # the T and CT side as unrelated examples. Exact same rows both ways.
    def both(z):
        z = z.reshape(len(a), 2, -1)
        return np.c_[z[:, 0] - z[:, 1], (z[:, 0] + z[:, 1]) * 0.5]

    focus = np.c_[np.ones(len(a)), both(static), g]
    geometry = np.c_[focus, both(shift)]
    variants = dict(state=focus, geometry=geometry, reverse=np.c_[focus, both(motion(-1))])
    for name, z in extra.items():
        variants[name] = np.c_[geometry, both(z)]
    variants["simple"] = np.c_[focus, both(extra["reports"])]
    return body, variants


def predict(u, x, y, fit, penalty=55):
    return ridge(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(y, dtype=float),
        fit,
        u["group"],
        u["folds"],
        penalty,
        True,
    )


def fit(u, x, forms, targets):
    # Common P(clean mutual) factorized into two quiet hazards and
    # the subsequent meeting probability, plus inverted factorization.
    valid = u["clean"]
    contact = u["mutual"]
    calm = u["lead"] >= 64
    half = u["lead"] >= 32
    total = u["q"] >= 0
    first = predict(u, x, np.c_[half, contact, valid], total, 30)
    second = predict(u, x, calm[:, None], half, 30)
    meeting = predict(u, x, contact[:, None], calm, 30)
    quiet = predict(u, x, calm[:, None], contact, 30)
    bank = {k: {} for k in first}
    for split, d in bank.items():
        before = first[split].clip(0.0001, 0.9999)
        end = second[split][:, 0].clip(0.0001, 0.9999)
        hit = meeting[split][:, 0].clip(0.0001, 0.9999)
        lead = quiet[split][:, 0].clip(0.0001, 0.9999)
        d["guard"] = before[:, 0] * end
        d["mass"] = (before[:, 0] * end * hit + before[:, 1] * lead) / 2
        d["plain"] = before[:, 2]
        d["all"] = before[:, 1]
    names = list(targets)[:-3]
    y = np.column_stack([targets[k] for k in names])
    for name, data in forms.items():
        est = predict(u, data, y, valid)
        for split, p in est.items():
            p = p.reshape(len(data), len(names), 2).clip(0.001, 0.999)
            p /= p.sum(2, keepdims=True).clip(min=1)
            bank[split][name] = p
    return bank, names


def evaluate(u, bank, targets, names):
    rows = []
    strata = dict(
        all=u["q"] >= 0,
        met=u["clean"],
        no_view=u["hidden"],
        one=u["heard"].sum(1) == 1,
        close=u["close"],
        only_motion=u["fast"].sum(1) == 1,
    )
    pairs = [
        ("reports", "geometry"),
        ("reports", "prior"),
        ("reports", "other"),
        ("reports", "unmasked"),
        ("reports", "source"),
        ("reports", "public"),
        ("reports", "pace"),
        ("geometry", "state"),
        ("geometry", "reverse"),
        ("history", "geometry"),
        ("simple", "state"),
        ("cadence", "geometry"),
        ("together", "cadence"),
        ("joint", "identity"),
        ("identity", "cadence"),
        ("compact", "geometry"),
    ]
    for split, d in bank.items():
        for j, task in enumerate(names):
            if split != "strict" and task not in ("free", "first", "convert"):
                continue
            truth = targets[task]
            for subset, m in strata.items():
                if subset != "all" and (split != "strict" or task not in ("free", "first")):
                    continue
                y = truth[m]
                mass = 1 if subset == "met" else d["mass"][m, None]
                error = {}
                rate = {}
                for model in sorted({name for pair in pairs for name in pair}):
                    p = d[model][m, j] * mass
                    delta = p - y
                    error[model] = np.sum(delta**2, 1) + delta.sum(1) ** 2
                    rate[model] = p.sum(1).mean()
                for a, b in pairs:
                    if task not in ("free", "first") and (a, b) not in [
                        ("reports", "geometry"),
                        ("together", "cadence"),
                        ("joint", "identity"),
                        ("identity", "cadence"),
                    ]:
                        continue
                    if subset not in ("met", "all") and (a, b) not in [
                        ("reports", "geometry"),
                        ("together", "cadence"),
                    ]:
                        continue
                    val = error[a]
                    prev = error[b]
                    rows.append(
                        dict(
                            split=split,
                            test=task,
                            subset=subset,
                            model=a,
                            ref=b,
                            n=m.sum(),
                            events=y.sum(),
                            rate=y.sum() / len(y),
                            expected=rate[a],
                            err=val.mean(),
                            prev=prev.mean(),
                            gain=(prev - val).mean(),
                            **stats(u["frame"] if subset == "all" else u["frame"][m], prev - val),
                        )
                    )
    return rows


def contrast(u, bank):
    q = u["q"]
    rows = []
    sources = dict(
        clean=u["heard"],
        before=u["old"],
        sprint=u["fast"],
        unmasked=u["blind"],
        message=u["stepped"],
        public=u["unknown"],
    )
    for group, flags in sources.items():
        ear = flags.argmax(1)
        by = ear == u["actor"]
        one = flags.sum(1) == 1
        move = u["fast"].sum(1) == 1
        prev = u["old"].sum(1) == 1
        agree = one & move & u["fast"][q, ear]
        cases = dict(
            met=u["clean"],
            quick=u["mutual"] & ~u["clean"],
            all=u["q"] >= 0,
            hidden=u["clean"] & u["hidden"],
            match=u["clean"] & agree,
            stable=u["clean"] & ~move,
            past=u["clean"] & ~prev,
            even=u["clean"] & (u["armed"].sum(1) == 2) & (np.abs(u["aim"][:, 0] - u["aim"][:, 1]) < 0.2),
        )
        for subset, scope in cases.items():
            if group != "clean" and subset != "met":
                continue
            m = scope & one
            if m.sum() < 10:
                continue
            good = u["mutual"] if subset != "all" else u["clean"]
            hp = u["removed"] * good
            live = (u["dead"] > 320) & good[:, None]
            kill = (u["kill"] <= 320) & good[:, None]
            first = good & by
            second = good & ~by
            own = u["win"] == (ear == 0)
            values = dict(
                hit=(first, second),
                free=(first & u["free"], second & u["free"]),
                hp=(first * hp, second * hp),
                lived=(live[q, ear], live[q, 1 - ear]),
                killed=(kill[q, ear], kill[q, 1 - ear]),
                won=(own, ~own),
            )
            for task, (a, b) in values.items():
                gap = a[m].astype(float) - b[m]
                rows.append(
                    dict(
                        test=task,
                        subset=subset,
                        split="descriptive",
                        model=group,
                        ref="source",
                        n=m.sum(),
                        events=a[m].sum(),
                        rate=a[m].mean(),
                        expected=b[m].mean(),
                        gain=gap.mean(),
                        **stats(u["frame"][m], gap),
                    )
                )
            if subset != "met" or group != "clean":
                continue
            for index, name in [(0, "free"), (1, "first")]:
                truth = by if index == 1 else by & u["free"]
                for method in ["reports", "cadence", "geometry", "identity", "together"]:
                    prob = bank["strict"][method][q, index, ear]
                    gap = truth[m] - prob[m]
                    rows.append(
                        dict(
                            test=name,
                            subset="residual",
                            split="strict",
                            model=method,
                            n=m.sum(),
                            events=truth[m].sum(),
                            rate=truth[m].mean(),
                            expected=prob[m].mean(),
                            gain=gap.mean(),
                            **stats(u["frame"][m], gap),
                        )
                    )
    return rows


def matched(u):
    # Within actual encounters, pair a one-way listener against another
    # participant with similar equipment, movement on both ends, and aim.
    idx = np.flatnonzero(u["clean"])
    loc = np.repeat(idx, 2)
    side = np.tile([0, 1], len(idx))

    def own(name):
        return u[name][loc, side]

    def enemy(name):
        return u[name][loc, 1 - side]

    flags = own("heard") & ~enemy("heard")
    muted = ~own("heard") & ~enemy("heard")
    opposite = ~own("heard") & enemy("heard")
    first = u["actor"][loc] == side
    tasks = dict(
        hit=first,
        free=first & u["free"][loc],
        hp=first * u["removed"][loc],
        alive=own("dead") > 320,
        killed=own("kill") <= 320,
        won=u["win"][loc] == (side == 0),
    )
    aim = np.sign(own("aim") - enemy("aim")) * (np.abs(own("aim") - enemy("aim")) > 0.2)
    motion = np.c_[own("fast"), enemy("fast")]
    gear = own("armed").astype(int) - enemy("armed").astype(int)
    cells = dict(
        aim=np.c_[side, gear, aim, u["close"][loc]],
        motion=np.c_[side, gear, aim, u["close"][loc], motion],
        tight=np.c_[side, gear, aim, u["close"][loc], motion, own("speed") > 0.5, enemy("speed") > 0.5],
    )
    rows = []
    frame = u["frame"].iloc[loc]
    for name, cell in cells.items():
        for ref, control in [("opposite", opposite), ("silent", muted)]:
            keep = control | flags
            slot = np.flatnonzero(keep)
            d = dict(frame=frame)
            tmp = strata(d, slot, cell[slot], tasks, [(name, flags)])
            for record in tmp:
                record["ref"] = ref
            rows.extend(tmp)
    return rows


def strata(t, idx, cell, tasks, contrasts):
    rows = []
    source = pd.factorize(pd.MultiIndex.from_arrays(cell.T))[0]
    n = source.max() + 1
    series = pd.factorize(t["frame"].series.iloc[idx])[0]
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
        effective[effective == 0] = np.nan
        valid = (yes[0] * no[0] > 0)[source]
        for key, s in tasks.items():
            a = (counts(take * s[idx]) * no / denom).sum(1) / effective
            b = (counts(~take * s[idx]) * yes / denom).sum(1) / effective
            interval = np.nanquantile(a - b, [0.025, 0.975])
            rows.append(
                dict(
                    test=key,
                    model=name,
                    ref="control",
                    subset="matched",
                    split="descriptive",
                    n=valid.sum(),
                    listeners=(valid & take).sum(),
                    rate=a[0],
                    expected=b[0],
                    gain=a[0] - b[0],
                    series_low=interval[0],
                    series_high=interval[1],
                )
            )
    return rows


def show(u, idx, key, prob, base):
    for j in idx:
        rec = u["frame"].iloc[j]
        print(
            key,
            rec.demo,
            rec["round"],
            "clock",
            u["r"][j],
            u["tick"][j],
            rec.seconds,
            "pair",
            slot(u["i"][j]),
            slot(u["b"][j]),
            "signals",
            u["heard"][j].astype(int).tolist(),
            "speed",
            np.round(250 * u["speed"][j]).astype(int).tolist(),
            "base",
            np.round(base[j], 3),
            "reports",
            np.round(prob[j], 3),
            "lead",
            u["lead"][j],
            "shots",
            u["shot"][j].tolist(),
            "hit",
            slot(u["s"][j, u["actor"][j]]) if u["mutual"][j] else "-",
            u["lag"][j],
            "hp",
            u["removed"][j],
            "kill",
            u["kill"][j].tolist(),
            "dead",
            u["dead"][j].tolist(),
            "winT",
            u["win"][j],
        )


def review(u, bank):
    p = bank["strict"]
    rows = []
    q = u["q"]
    single = u["heard"].sum(1) == 1
    ear = u["heard"].argmax(1)
    base = p["geometry"][:, 0] * p["mass"][:, None]
    for name in ["geometry", "reports", "cadence", "compact", "together"]:
        for j, key in [(0, "free"), (1, "first")]:
            prob = p[name][:, j] * p["mass"][:, None]
            direction = prob.argmax(1)
            score = prob.max(1)
            full = u["clean"] & (u["free"] if j == 0 else True)
            eligible = u["mutual"] & (u["free"] if j == 0 else True)
            for label, eligible_call in [("alert", q >= 0), ("listener", single & (direction == ear))]:
                if label == "listener" and (j or name not in ["geometry", "reports"]):
                    continue
                top = np.zeros(u["r"].max() + 1)
                np.maximum.at(top, u["r"][eligible_call], score[eligible_call])
                budget = np.partition(top, -100)[-100]
                for level in [0.04, 0.08, 0.12, 0.16, 0.2, budget]:
                    if level <= 0:
                        continue
                    ix = alerts(u, 0, eligible_call & (score >= level), score)
                    if len(ix) < 5:
                        continue
                    good = ix[full[ix] & (direction[ix] == u["actor"][ix])]
                    row = dict(
                        test=key,
                        model=name,
                        subset=label if level != budget else label + "100",
                        split="strict",
                        n=len(ix),
                        threshold=level,
                        events=len(good),
                        rate=len(good) / len(ix),
                        expected=score[ix].mean(),
                        pair=u["clean"][ix].sum(),
                        opposite=(full[ix] & (direction[ix] != u["actor"][ix])).sum(),
                        early=((u["lead"][ix] < 64) & eligible[ix]).sum(),
                        quick=(u["lead"][ix] < 64).sum(),
                        alive=(u["dead"][good, direction[good]] > 320).sum(),
                    )
                    if len(good):
                        row.update(
                            lead=np.median(u["lead"][good]) / 64,
                            damage=np.median(u["lag"][good]) / 64,
                            hp=u["removed"][good].mean(),
                        )
                    rows.append(row)
                    if name == "reports" and label == "listener" and level == budget:
                        gap = prob[q, direction] - base[q, direction]
                        ix = ix[np.argsort(-gap[ix])]
                        for tag, yes in [
                            ("kill", full & (direction == u["actor"]) & (u["kill"][q, direction] <= 320)),
                            ("opposite", full & (direction != u["actor"])),
                            ("fast", u["mutual"] & ~u["clean"]),
                            ("absent", ~u["mutual"]),
                        ]:
                            show(u, ix[yes[ix]][:1], tag, prob, base)
    return rows


def main():
    u, f = data()
    step = steps(u)
    x, forms = design(u, f, step)
    del f
    target = outcome(u)
    bank, names = fit(u, x, forms, target)
    rows = evaluate(u, bank, target, names)
    rows.extend(contrast(u, bank))
    rows.extend(matched(u))
    rows.extend(review(u, bank))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "dioptasecue.csv", index=False, float_format="%.10f")
    print(
        table.loc[
            table.subset.eq("all") & table.test.eq("free") & table.split.eq("strict"),
            ["model", "ref", "n", "events", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
