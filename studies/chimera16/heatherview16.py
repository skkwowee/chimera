"""Heather. Paired danger after a teammate dies.

Development only. At each active opposing firearm kill, take the two
living teammates closest by straight line to their fallen ally's last
marker (-16 ticks). Keep the roles and marker fixed. Forecast at the
kill and again +32 ticks if both helpers and original killer still
live and the round remains active. The killer's public survival only
is required, never their location. Frozen uses the same +32 risk set
and its training rows, with kill-time inputs. The start clock keeps
all original pairs regardless of later events.

Primary: updated vs frozen Brier at +32 on losing either helper without
a durable trade. Death is any cause. Durable means either member kills
the original killer with gunfire then lives through +128 or round end
if earlier. The original killer can be otherwise eliminated and the
loss still counted. This proxy does not require deaths by the same
opponent. Both is losing both, collapse requires both falling to the
original killer. Rescue requires a durable trade with neither dying.
Follow measures any return firearm HP to that killer after the pause
while neither dies, Help requires both helpers dealing opposing gun
damage (possibly different targets). Late is loss with first death
at least 64 ticks after forecast. All forecasts stop 128 ticks after
the original kill. No later eligibility requirement.

Use team telemetry, public clock and roster, approximate shared
visual contact and anonymous sound estimates only. Screen checks
geometry, smoke, FOV, scope and flash at discrete landmarks. Sound
uses Elderberry step and firearm events in 125ms bins, 1100/2000
unit radii, suppressing reports coincident with in-range friendly
emissions. No enemy identity, unseen rival geometry or future action
in forecasts. Potential signals are not evidence of awareness or
causal effects of staying together.

Risk (a resolution) is the union of any member dying or the original
killer being killed by a member. Equals the disjoint sum of Loss and
Durable. Trigger is the earliest such death. Delayed requires at least
a second to trigger. Lead reports median seconds among hits to the
target (second death for Both). Long counts hits with at least 1s to
that target, trigger_long requires 1s to trigger, before_both requires
1s to first member death or no death. Shots and injuries can be earlier.

State adds new roster, pair state, equipment proxies, proximity and
screen estimates to Frozen. Action further adds personal HP changes,
steps and friendly discharges. Path adds trajectories. Full then adds
post-kill pulse flags for each listener (including front vs other in
the latest 16 ticks). Guns and Steps retain only that new channel.
Early and Recent compare occupancy bits for +1..16 vs +17..32.
Listener randomly exchanges the two pulse histories for half the
episodes in expectation. Swap also exchanges movement and actions.
Near and Far retain just one helper's new actions, movement and
pulses on top of State. Noeye, Noact and Nomove drop new screens,
action or movement. Sync adds paired movement and activity interactions.
Turn adds yaw shift toward earlier lateral reports. Wrong substitutes
partner bearings. At the kill itself, Silent drops pulses, Nomove
drops motion and Near removes farther helper action, movement, pulses.

Blind requires neither pair member currently seeing an opponent.
Quiet means neither fired in the last 32 ticks. Unhurt requires both
having unchanged health since the kill. Clear includes all three.
Pulse groups separate potential early and late gun reports on Clear
rows, relative to the held Path estimate, preserving all qualifiers.

Strict refits exclude both teams, tournament and map. Teams allows
shared maps. Maps excludes only map. These overlap. Ridge penalty 25
except intercept. Series bootstrap uses 5000 draws at fixed fits.
Q estimates Durable conditional on resolution, trained and scored on
resolutions but predicted for all rows. Net scores squared error for
+1 Durable, -1 Loss, else zero via P(Risk)*(2Q-1). Chance updates
only Risk and Direction only Q. Direct subtracts separate marginal
predictions. Dependence compares both deaths vs product of marginal
risks. First qualifying alerts per round, ties by highest then row.
Calls, Pulse and Dependence gain is observed minus forecast. Matched
uses correct direction per Full alert (non-resolution scores zero)
versus Frozen. All other gains are held squared error reductions.
Unadjusted exploratory checks. No validation or confirmation.

"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, load, norm
from elderberryview16 import events, wrap
from foxgloveview16 import matrix, sight, sound
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalbank16 import geometry


def read(d):
    base, raw = load()
    parts = []
    rem = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as z:
            parts.append((z["ix"], z["kills"], z["x"][:, :8]))
        with np.load(OUT / f"camelliacue-{k}-local.npz") as z:
            rem.append((z["ix"], z["remaining"]))
    order = np.concatenate([p[0] for p in parts]).argsort()[base["idx"]]
    times = np.concatenate([p[1] for p in parts])[order]
    np.testing.assert_array_equal(times, np.c_[base["r"], base["tick"], base["i"], base["j"]])
    x = np.concatenate([p[2] for p in parts])[order]
    np.testing.assert_array_equal(x[:, [1, 3]], base["x"])
    end = np.concatenate([p[1] for p in rem])[np.concatenate([p[0] for p in rem]).argsort()[base["idx"]]]
    anchor = x[np.arange(len(x)), 1, base["j"]]
    allies = base["live"] & (np.arange(10) // 5 == base["j"][:, None] // 5)
    use = (allies.sum(1) >= 2) & (anchor[:, 5] > 0)
    dist = np.where(allies, norm(x[:, 3, :, :3] - anchor[:, None, :3]), np.inf)
    pair = np.argsort(dist, axis=1, kind="stable")[use, :2]
    t = {k: v[use] for k, v in base.items()}
    t.update(pose=x[use].copy(), markers=anchor[use], pair=pair, end=end[use])
    row = np.arange(len(pair))
    live = t["pose"][:, 7, :, 5] > 0
    t["next"] = (t["end"] > 32) & live[row, t["i"]] & live[row[:, None], pair].all(1)
    print("pairs, updated", len(pair), t["next"].sum(), flush=True)
    # Carry missing history from another pose already available at kill.
    for k in [2, 1, 0]:
        absent = norm(t["pose"][:, k, :, :3]) == 0
        t["pose"][:, k][absent] = t["pose"][:, k + 1][absent]
    active = t["next"]
    t["later"] = np.zeros_like(t["geom"][:, 1])
    t["later"][active] = geometry(d, t["pose"][active, 7:8], t["r"][active], t["seconds"][active, None] + 0.5)[:, 0]
    for age, poses in [(0, [0, 1, 2, 3]), (32, [3, 5, 6, 7])]:
        u = dict(
            r=t["r"],
            tick=t["tick"] + age,
            i=t["i"],
            past=t["pose"][:, poses],
            x=t["pose"][:, poses[1::2]],
            e=row.repeat(2),
            actor=pair.ravel(),
        )
        events(u, raw)
        t["pulse" + str(age)] = u
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    direct = np.zeros((len(row), 2), bool)
    for n, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, _ = raw[a:b].T
        ok = (i == t["i"][n]) & (gun == 1) & (kind == 1) & (tick > t["tick"][n]) & (tick <= t["tick"][n] + 128)
        direct[n] = np.isin(pair[n], j[ok])
    t["collapse"] = direct.all(1)
    return t


def targets(t, age, d):
    u = t["pulse" + str(age)]

    def delay(key):
        return u[key].reshape(-1, 2)

    horizon = 128 - age
    fall = delay("death")
    death = fall <= horizon
    trade = delay("trade") <= horizon
    durable = (trade & ~death).any(1)
    pairloss = death.any(1) & ~durable
    anyreply = (delay("reply") <= horizon).any(1)
    wait = fall.min(1)
    trigger = np.minimum(wait, delay("trade").min(1))
    return dict(
        risk=pairloss | durable,
        delayed=(pairloss | durable) & (trigger >= 64),
        loss=pairloss,
        late=pairloss & (wait >= 64),
        one=death.any(1),
        both=death.all(1),
        collapse=t["collapse"],
        trade=trade.any(1),
        durable=durable,
        rescue=durable & ~death.any(1),
        follow=anyreply & ~death.any(1),
        help=(delay("deal") <= horizon).all(1),
        near=death[:, 0],
        far=death[:, 1],
        win=(d.win.to_numpy()[t["r"]] == (t["j"] < 5)),
    ), dict(
        risk=trigger,
        delayed=trigger,
        loss=wait,
        late=wait,
        one=wait,
        both=fall.max(1),
        collapse=fall.max(1),
        trade=delay("trade").min(1),
        durable=delay("trade").min(1),
        rescue=delay("trade").min(1),
        follow=delay("reply").min(1),
        help=delay("deal").max(1),
    )


def build(t, age):
    u = t["pulse" + str(age)]
    e, i = u["e"], u["actor"]
    n = len(t["r"])
    pos = u["past"][e, :, i].astype(float)
    me = pos[:, 3]
    mark = t["markers"][e, :3]
    geom = t["later"] if age else t["geom"][:, 1]
    screen = sight(geom, e, i)
    mates = np.arange(10) // 5 == i[:, None] // 5
    live = u["past"][:, 3, :, 5] > 0
    recent = u["own"][e, i]
    others = mates & live[e] & (np.arange(10) != i[:, None])
    shots = u["own"][e, :, 1].sum(2) > 0
    helmet = t["helmet"][e, 1, i]
    gun = t["weapon"][e, 1, i]
    # Known active gun at kill only. Deployment changes at +32 use proxies.
    main = np.isin(gun, ["ak47", "galilar", "m4a1", "m4a1_silencer", "famas", "aug", "sg556", "ssg08", "awp"])
    grip = (me[:, 8] > 0) & (me[:, 9] == 0) & (me[:, 14] <= 0)

    def oriented(a):
        p = pos[:, a]
        ray = mark - p[:, :3]
        gap = norm(ray)
        yaw = np.deg2rad(p[:, 3])
        face = (ray[:, 0] * np.cos(yaw) + ray[:, 1] * np.sin(yaw)) / np.maximum(gap, 1)
        return gap, face

    gap, face = oriented(3)
    close = np.exp(-gap / 480)
    room = norm(u["past"][e, 3, :, :3] - me[:, None, :3])
    static = np.c_[
        me[:, 5] / 100,
        me[:, 5] < 35,
        me[:, 6] / 100,
        me[:, 7] / 5000,
        me[:, 8].clip(0, 30) / 30,
        me[:, 8] < 4,
        me[:, 9:12],
        me[:, 14] > 0,
        abs(me[:, 4]) / 45,
        grip,
        main,
        gun != "",
        helmet,
        gap / 1200,
        close,
        face,
        face > 0.95,
        face * close,
        close * grip,
        (others * np.exp(-room / 550)).sum(1),
    ]
    vision = np.c_[screen, screen[:, 0] * grip, screen[:, 2] * grip, screen[:, 0] * close]

    def motion(a, b):
        prev = pos[:, a]
        after = pos[:, b]
        yaw = wrap(after[:, 3] - prev[:, 3])
        g0, f0 = oriented(a)
        g1, f1 = oriented(b)
        return np.c_[norm(after[:, :2] - prev[:, :2]) / 60, abs(yaw) / 60, abs(yaw) > 12, (g0 - g1) / 60, f1 - f0]

    stride = motion(0, 1)
    now = motion(1, 3)
    move = np.c_[stride, now, stride[:, 0] - now[:, 0], (stride[:, 0] > 0.55) & (now[:, 0] < 0.25), now[:, 3] * close]
    injury = (pos[:, 0, 5] - me[:, 5]) / 100
    action = np.c_[
        injury,
        injury > 0,
        recent.sum(2),
        recent[:, 1, :2].sum(1) > 0,
        recent[:, 1, 2:].sum(1) > 0,
        (shots & others).sum(1),
        (shots * others * np.exp(-room / 500)).max(1),
    ]
    step, gunshot, _, _ = sound(u, e, i)
    pulse = np.c_[step, gunshot]
    bits = u["sounds"][e, i].any(3)

    def pair(z):
        return z.reshape(n, 2, -1).astype(float)

    # Move relative to reported bearing from previous clock.
    past = t["pulse0"]
    lateral = past["sounds"][e, i, :, :2].any(2)
    axis = lateral[:, :, 1].astype(float) - lateral[:, :, 3]
    delta = np.sin(np.deg2rad(wrap(me[:, 3] - pos[:, 0, 3])))

    def align(cue):
        shift = cue * delta[:, None]
        return np.c_[shift, shift > 0.2, shift < -0.2]

    def pack(z):
        return pair(z).reshape(n, -1)

    def together(z):
        a, b = pair(z).transpose(1, 0, 2)
        return np.c_[a * b, abs(a - b)]

    a, b = t["pair"].T
    row = np.arange(n)
    seen = (geom[row, a, :, 3] > 0) & (geom[row, b, :, 3] > 0) & (np.arange(10) // 5 != a[:, None] // 5)
    sector = pair(vision)[:, :, 0]
    dist = norm(me[::2, :3] - me[1::2, :3])
    team = np.c_[
        t["j"] < 5,
        t["seconds"] / 90,
        me[::2, 13],
        others[::2].sum(1),
        ((~mates[::2]) & live).sum(1),
        dist / 1200,
        np.exp(-dist / 450),
        geom[row, a, b, 1:3],
        np.cos(np.deg2rad(me[::2, 3] - me[1::2, 3])),
    ]
    overlap = np.c_[seen.any(1), sector.prod(1), sector.sum(1) > 0]
    sync = np.c_[
        together(now[:, [0, 2, 3, 4]]),
        together(np.c_[grip, injury > 0, recent[:, 1].sum(1) > 0, close]),
        together(np.c_[step[:, :2].any(1), gunshot[:, :2].any(1)]),
    ]
    return dict(
        fresh=pack(bits[:, :, :2]),
        old=pack(bits[:, :, 2:]),
        steps=pack(step),
        guns=pack(gunshot),
        team=team,
        gear=pack(static),
        view=np.c_[pack(vision), overlap],
        move=pack(move),
        act=pack(action),
        pulse=pack(pulse),
        sync=sync,
        align=pack(align(axis)),
        wrong=pack(align(axis[np.arange(len(axis)) ^ 1])),
        turned=pair(now[:, 2]).sum((1, 2)) > 0,
        blind=sector.sum(1) == 0,
        ready=pair(grip).prod((1, 2)) > 0,
        shot=pair(recent[:, 1].sum(1) > 0).sum((1, 2)) > 0,
        step=pair(step[:, :2].any(1)).sum((1, 2)) > 0,
    )


def design(initial, current):
    names = ["gear", "move", "act", "pulse"]

    def pairparts(z):
        out = dict(team=z["team"], view=z["view"])
        for key in names:
            a, b = np.split(z[key], 2, axis=1)
            out["n" + key] = a
            out["f" + key] = b
        return out

    blocks = dict(unit=np.ones((len(initial["team"]), 1)), **pairparts(initial))
    old = " ".join(blocks)
    if current is None:
        specs = dict(
            full=old,
            silent=old.replace("npulse fpulse", ""),
            nomove=old.replace("nmove fmove", ""),
            near=old.replace("fmove", "").replace("fact", "").replace("fpulse", ""),
        )
    else:
        fresh = pairparts(current)
        blocks.update({"u" + k: v for k, v in fresh.items()})
        blocks.update({key: current[key] for key in ["sync", "align", "wrong", "fresh", "old", "steps", "guns"]})
        swap = np.arange(len(current["gear"]) * 2) ^ np.random.default_rng(16).integers(
            0, 2, len(current["gear"])
        ).repeat(2)
        for key in names[1:]:
            blocks["swap" + key] = current[key].reshape(len(swap), -1)[swap].reshape(len(current["gear"]), -1)
        state = old + " uteam ungear ufgear uview"
        common = state + " unact ufact"
        path = common + " unmove ufmove"
        full = path + " unpulse ufpulse"
        specs = dict(
            guns=path + " guns",
            steps=path + " steps",
            recent=path + " fresh",
            early=path + " old",
            frozen=old,
            state=state,
            action=common,
            path=path,
            full=full,
            near=state + " unact unmove unpulse",
            far=state + " ufact ufmove ufpulse",
            swap=state + " swapact swapmove swappulse",
            listener=path + " swappulse",
            sync=full + " sync",
            turn=full + " sync align",
            wrong=full + " sync wrong",
            noeye=full.replace("uview", ""),
            noact=state + " unmove ufmove unpulse ufpulse",
            nomove=common + " unpulse ufpulse",
        )
    return matrix(blocks, specs)


def contest(d, r, tick, x, specs, pred, y, groups, rows):
    """Conditional direction among resolutions, also integrated prospectively."""
    from exactbridge16 import partners

    risk = y["loss"] | y["durable"]
    won = y["durable"]
    assert not (y["loss"] & won).any()
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    gram = []
    moment = []
    for j in range(len(ix)):
        a = (j == g) & risk
        gram.append(x[a].T @ x[a])
        moment.append(x[a].T @ won[a])
    gram = np.stack(gram)
    moment = np.stack(moment)
    names = ["frozen", "state", "full", "noeye", "noact", "path", "swap", "near"]
    q = {name: np.zeros(len(r)) for name in names}
    for tr, te in partners(d, r[ix], 0, "both", True):
        stat = gram[tr].sum(0)
        cov = moment[tr].sum(0)
        b = np.flatnonzero(te[g])
        for name, c in ((j, specs[j]) for j in names):
            ridge = np.eye(len(c)) * 25
            ridge[0, 0] = 0
            coef = np.linalg.solve(stat[np.ix_(c, c)] + ridge, cov[c])
            q[name][b] = (x[np.ix_(b, c)] @ coef).clip(0, 1)
    sign = won.astype(float) - y["loss"]
    p = {name: pred[name]["risk"] for name in names}
    expectation = {name: p[name] * (2 * q[name] - 1) for name in names}
    expectation.update(
        chance=p["full"] * (2 * q["frozen"] - 1),
        direction=p["frozen"] * (2 * q["full"] - 1),
        direct=pred["full"]["durable"] - pred["full"]["loss"],
        direct0=pred["frozen"]["durable"] - pred["frozen"]["loss"],
    )
    base = [
        ("full", "frozen"),
        ("full", "state"),
        ("full", "path"),
        ("full", "near"),
        ("full", "noeye"),
        ("full", "noact"),
        ("full", "swap"),
    ]
    for scope in ("all", "blind", "quiet", "unhurt"):
        mask = groups[scope]
        for key, outcome, eligible, scores, checks in [
            ("q", won, mask & risk, q, base),
            (
                "net",
                sign,
                mask,
                expectation,
                base
                + [
                    ("chance", "frozen"),
                    ("direction", "frozen"),
                    ("full", "chance"),
                    ("full", "direct"),
                    ("direct", "direct0"),
                ],
            ),
        ]:
            truth = outcome[eligible]
            stats = bootstrap(d, r[eligible])
            for name, ref in checks if scope == "all" else checks[:2]:
                v = scores[name][eligible]
                loss = (truth - v) ** 2
                other = (truth - scores[ref][eligible]) ** 2
                rows.append(
                    dict(
                        age=32,
                        test="resolution",
                        scope=scope,
                        split="strict",
                        target=key,
                        model=name,
                        ref=ref,
                        n=len(truth),
                        rate=truth.mean(),
                        pred=v.mean(),
                        brier=loss.mean(),
                        baseline=other.mean(),
                        **stats(other - loss),
                    )
                )
    # Risk of losing both players if their outcomes were independent.
    both = y["both"]
    indie = pred["full"]["near"] * pred["full"]["far"]
    direct = pred["full"]["both"]
    for name, score in [("full", direct), ("independent", indie)]:
        for cut in (0, 0.1):
            ids = np.arange(len(r)) if not cut else first(r, tick, score, score >= cut)
            truth = both[ids]
            rows.append(
                dict(
                    age=32,
                    test="dependence",
                    scope="all",
                    split="strict",
                    target="both",
                    model=name,
                    n=len(ids),
                    cut=cut,
                    hits=truth.sum(),
                    pred=score[ids].mean(),
                    rate=truth.mean(),
                    brier=((truth - score[ids]) ** 2).mean(),
                    **bootstrap(d, r[ids])(truth - score[ids]),
                )
            )
    # Same first high-risk pauses: ability to name the more likely outcome.
    for cut in [0.4, 0.6]:
        ids = first(r, tick, p["full"], p["full"] >= cut)
        truth = risk[ids]
        for name in ["full", "state", "frozen", "noeye", "path"]:
            called = (q[name][ids] >= 0.5) == won[ids]
            ref = ((q["frozen"][ids] >= 0.5) == won[ids]) & truth
            right = called & truth
            rows.append(
                dict(
                    age=32,
                    test="matched",
                    scope="all",
                    split="strict",
                    target="risk",
                    model=name,
                    ref="frozen",
                    n=len(ids),
                    hits=truth.sum(),
                    pred=p["full"][ids].mean(),
                    rate=truth.mean(),
                    cut=cut,
                    right=right.sum(),
                    other=ref.sum(),
                    **bootstrap(d, r[ids])(right.astype(float) - ref),
                )
            )


def compare(d, t, start, current, age, rows):
    valid = t["next"] if age else np.ones(len(t["r"]), bool)
    ix = np.flatnonzero(valid)
    r = t["r"][ix]
    tick = t["tick"][ix] + age
    z = current if age else start
    x, specs = design(start, current if age else None)
    targets_all, wait = targets(t, age, d)
    y = {k: v[ix] for k, v in targets_all.items()}
    multi = z["turned"][ix]
    blind = z["blind"][ix]
    ready = z["ready"][ix]
    quiet = ~z["shot"][ix]
    calls_start = first(r, tick, np.zeros(len(r)), np.ones(len(r), bool))
    initial = np.zeros(len(r), bool)
    initial[calls_start] = True
    for split, pred in forecast(d, dict(r=r), x[valid], specs, y):
        strict = split == "strict"
        groups = {"all": np.ones(len(ix), bool)}
        if strict:
            groups.update(
                unhurt=(t["pose"][ix[:, None], 7, t["pair"][ix], 5] == t["pose"][ix[:, None], 3, t["pair"][ix], 5]).all(
                    1
                ),
                first=initial,
                blind=blind,
                quiet=quiet,
                ready=ready,
                turn=multi,
                step=z["step"][ix],
            )
        if strict and age:
            clear = groups["unhurt"] & quiet & blind
            groups["clear"] = clear
            clips = t["pulse32"]
            sounds = clips["sounds"][clips["e"], clips["actor"], 1].any(2).reshape(-1, 2, 4)[ix]
            first_half = sounds[:, :, 2:].any((1, 2))
            second_half = sounds[:, :, :2].any((1, 2))
            for code, label in enumerate(["none", "early", "late", "both"]):
                loc = clear & ((first_half.astype(int) + 2 * second_half) == code)
                a = pred["path"]["risk"][loc]
                truth = y["risk"][loc]
                lag = wait["risk"][ix[loc]][truth]
                rows.append(
                    dict(
                        age=age,
                        test="pulse",
                        scope="clear",
                        split=split,
                        target="risk",
                        model="path",
                        ref=label,
                        n=len(a),
                        hits=truth.sum(),
                        rate=truth.mean(),
                        pred=a.mean(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        long=(lag >= 64).sum(),
                        lost=y["loss"][loc].sum(),
                        trades=y["durable"][loc].sum(),
                        **bootstrap(d, r[loc])(truth - a),
                    )
                )
        for scope, mask in groups.items():
            stats = bootstrap(d, r[mask])
            ref = "frozen" if age else "silent"
            checks = [("full", ref)]
            if scope == "all":
                if age:
                    checks.extend(
                        [
                            ("full", "guns"),
                            ("full", "steps"),
                            ("recent", "early"),
                            ("full", "listener"),
                            ("full", "near"),
                            ("full", "path"),
                            ("full", "noact"),
                            ("full", "nomove"),
                            ("full", "noeye"),
                            ("full", "swap"),
                            ("sync", "full"),
                            ("turn", "sync"),
                        ]
                    )
                    if strict:
                        checks.extend(
                            [
                                ("full", "far"),
                                ("state", "frozen"),
                                ("action", "state"),
                                ("path", "action"),
                                ("turn", "wrong"),
                            ]
                        )
                else:
                    checks.extend([("full", "near"), ("full", "nomove")])
            if age and scope in ("blind", "quiet", "unhurt", "clear"):
                checks.extend(
                    [("full", "path"), ("full", "listener"), ("full", "guns"), ("full", "steps"), ("recent", "early")]
                )
            for name, other in checks:
                labels = ["risk", "loss", "durable"] if scope != "all" or not strict else list(y)

                if scope == "all" and strict and (name, other) == ("full", ref):
                    print(
                        age,
                        "cases",
                        len(r),
                        "rounds",
                        len(calls_start),
                        "labels",
                        {k: int(v.sum()) for k, v in y.items()},
                    )
                for key in labels:
                    truth = y[key][mask]
                    score = pred[name][key][mask]
                    base = pred[other][key][mask]
                    err = (truth - score) ** 2
                    alt = (truth - base) ** 2
                    entry = dict(
                        age=age,
                        test="brier",
                        scope=scope,
                        split=split,
                        target=key,
                        model=name,
                        ref=other,
                        n=len(err),
                        hits=truth.sum(),
                        rate=truth.mean(),
                        pred=score.mean(),
                        brier=err.mean(),
                        baseline=alt.mean(),
                        **stats(alt - err),
                    )
                    rows.append(entry)
        if not strict:
            continue
        if age:
            contest(d, r, tick, x[valid], specs, pred, y, groups, rows)
        tests = dict(
            risk=[0.4, 0.6, 0.75],
            delayed=[0.15, 0.25],
            loss=[0.25, 0.4, 0.55],
            durable=[0.2, 0.35, 0.5],
            both=[0.05, 0.10],
            late=[0.1, 0.15],
            follow=[0.25, 0.4],
        )
        for key, cuts in tests.items():
            for cut in cuts:
                for name in ["full", ref]:
                    score = pred[name][key]
                    ids = first(r, tick, score, score >= cut)
                    if len(ids) < 15:
                        continue
                    truth = y[key][ids]
                    lag = wait[key][ix[ids]][truth]
                    a = ix[ids]
                    falls = t["pulse" + str(age)]["death"].reshape(-1, 2)[a].min(1)
                    rows.append(
                        dict(
                            age=age,
                            test="calls",
                            scope="all",
                            split=split,
                            target=key,
                            model=name,
                            cut=cut,
                            rounds=len(calls_start),
                            n=len(ids),
                            hits=truth.sum(),
                            pred=score[ids].mean(),
                            rate=truth.mean(),
                            lead=np.median(lag) / 64 if len(lag) else np.nan,
                            long=(lag >= 64).sum(),
                            before_both=((falls >= 64) & truth).sum(),
                            trigger_long=((wait["risk"][a] >= 64) & truth).sum(),
                            lost=y["loss"][ids].sum(),
                            trades=y["durable"][ids].sum(),
                            double=y["both"][ids].sum(),
                            wins=y["win"][ids].sum(),
                            **bootstrap(d, r[ids])(truth - score[ids]),
                        )
                    )
                    if age and name == "full" and key == "risk" and cut == 0.4:
                        for result in [y["loss"][ids], y["durable"][ids], ~truth]:
                            seen = result & clear[ids] & first_half[ids] & (wait["risk"][a] >= 64)
                            options = np.flatnonzero(seen)
                            if len(options):
                                k = options[(score[ids] - pred["path"][key][ids])[options].argmax()]
                                j = a[k]
                                print(
                                    "clear gun risk r tick pair path updated death trade",
                                    r[ids[k]],
                                    tick[ids[k]],
                                    t["pair"][j],
                                    round(pred["path"][key][ids[k]], 4),
                                    round(score[ids[k]], 4),
                                    *[t["pulse32"][v].reshape(-1, 2)[j] for v in ("death", "trade")],
                                )
                    if age and name == "full" and key == "loss" and cut == 0.4:
                        for outcome in (
                            truth & (falls >= 64),
                            y["both"][ids],
                            y["durable"][ids],
                            ~truth & ~y["durable"][ids],
                            truth & z["blind"][a] & z["step"][a] & (falls >= 64),
                        ):
                            ok = np.flatnonzero(outcome)
                            if len(ok):
                                k = ok[score[ids[ok]].argmax()]
                                j = a[k]
                                print(
                                    "case r tick pair blind step frozen updated death trade",
                                    t["r"][j],
                                    t["tick"][j] + age,
                                    t["pair"][j],
                                    z["blind"][j],
                                    z["step"][j],
                                    round(pred[ref][key][ids[k]], 4),
                                    round(score[ids[k]], 4),
                                    *[t["pulse32"][v].reshape(-1, 2)[j] for v in ("death", "trade")],
                                )
        if age:
            for scope, mask in dict(
                all=np.ones(len(r), bool),
                no_view=blind,
                unhurt=(t["pose"][ix[:, None], 7, t["pair"][ix], 5] == t["pose"][ix[:, None], 3, t["pair"][ix], 5]).all(
                    1
                ),
            ).items():
                for key in ("loss", "durable"):
                    shift = pred["full"][key] - pred["frozen"][key]
                    for sign in (-1, 1):
                        ids = first(r, tick, sign * shift, mask & (sign * shift >= 0.15))
                        if len(ids) < 15:
                            continue
                        truth = y[key][ids]
                        score = pred["full"][key][ids]
                        base = pred["frozen"][key][ids]
                        rows.append(
                            dict(
                                age=age,
                                test="shift",
                                scope=scope,
                                split=split,
                                target=key,
                                model="full",
                                ref="frozen",
                                n=len(ids),
                                hits=truth.sum(),
                                cut=sign * 0.15,
                                rate=truth.mean(),
                                pred=score.mean(),
                                baseline=base.mean(),
                                **bootstrap(d, r[ids])((truth - base) ** 2 - (truth - score) ** 2),
                            )
                        )


def main():
    d = development()[0]
    t = read(d)
    start = build(t, 0)
    later = build(t, 32)
    rows = []
    for age in [0, 32]:
        compare(d, t, start, later, age, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "heatherview.csv", index=False, float_format="%.8f")
    print(
        table.query("scope=='all' and split=='strict' and test=='brier' and target=='loss'")[
            ["age", "model", "ref", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        table.query("test=='calls' and model=='full'")[
            ["age", "target", "cut", "n", "hits", "pred", "rate", "lead", "long"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
