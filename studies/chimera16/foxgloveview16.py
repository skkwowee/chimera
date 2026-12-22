"""Foxglove. Personal movement before a potential return shot.

Every active Dahlia gun kill in development. Exclude the killer. Require
a living player who averaged at least 150 horizontal units per second
both over the last quarter second and the last eighth, with no recorded
firearm discharge during the last half second. Include both sides, no
future screening at the initial clock. Dahlia poses are aligned to ticks.
Second clock at +24 ticks: require a living actor with no firearm shot
or opposing firearm injury since the pause. Report each risk set separately.
All timings in ticks from the kill, 64 per second.

Fixed primary: eligible actor fires strictly before taking opposing gun
HP, during ticks 25..88. Compare observed deceleration at tick 24 against
previous movement and turn, current aim, shared friendly activity, gear,
estimated screen contact and possible acoustic reports. Additional labels
through tick 128. First damaging hit dealt before taking gun HP and still
alive (Safe), any such outgoing gun HP to the original killer by a teammate
of the victim (Reply), taking opposing gun damage first (Danger), any death,
and eventual team win. Late requires a first firearm shot in +88..128
strictly before gun injury, hence one second minimum from the second pause.

Stop requires a drop below 60 horizontal units per second over ticks 16..24.
Hold means at least 150. Stopfire and Holdfire require waiting for the
second pause, then Fire. All original clocks remain in these outcomes even
if the round ends or the player dies. Measured chord speeds are proxies
for activity and can reflect a direction reversal, collisions or injury.
There is no assertion of a deliberate counter-strafe or a causal benefit.

Only own and shared friendly telemetry, public roster, map clock and replay
estimates of visual or acoustic opportunities enter features. Use Salal
wall, smoke, FOV, flash and scope estimates. Follow Elderberry possible
step and gun reports at nominal 1100 and 2000 units in 125ms bins, suppress
any matching in-range friendly report, ignore self. Anonymous directional
proxies neither prove awareness nor identify a target. No unseen rival
geometry or identity enters advice. All inputs respect their own clock.

Fourteen otherwise selected rows lacked a complete history and are
excluded. For pulse range calculations only, hold a later pre-pause pose
when the earlier position is missing. Anonymous cues do not establish
perception or intent. No future frame is used to select initial movers.

Base uses clock, team counts, gear, health, proximity, prior strides,
turns, friendly gunfire, screen contacts and friendly marker geometry.
Cue adds own acoustic estimates. Gun and Step keep one channel. Peer
cycles reports to a different eligible teammate in the same role or
retains own reports when alone, Past uses only ages 16..31 ticks in
place of the latest 16. Opening Step and Gun rows are not exclusive.
Screen approximations include smoke, flash, scope and wall geometry.
Marker uses the fallen teammate's pose at -16 or the friendly killer's
at the kill. Positive gains favor the row model. Opening and Calls use
observed minus predicted. First threshold crossing per round, ties to
higher scores then row order. Median lead on hits in seconds. Long is
correct with at least a second of lead.

At +24 Frozen is the initial cue design refit on currently eligible
rows. Current adds own state, aim, turn, estimates of contact, friendly
activity and more recent sound. Actual adds the speed trajectory over
the last three eighth-second bins, Prior shifts this history back one bin.
Other cycles speeds among same-role eligible teammates. Speed keeps just
the latest speed and stop flag. Window adds contrasts with previous stops.
Pace adds total horizontal displacement and Fine adds detailed speeds too.
Sync adds interactions between the original recent pulses and deceleration.
Lag and Wrong replace only those interacting pulses with earlier or peer
reports. Fast, Soon and Firsthalf limit Fire to the following 8, 16 and
32 ticks. Edge is dealing before receiving gun HP by +128. Risk means
either Edge or Danger. Neither includes ties. Net scores squared error of
Edge minus Danger. Given retrospectively conditions on Risk for direction
scoring only, normalizing the two predictions after adding .005 to each.

Match stops across rounds to holds without replacement. Require same side,
role, possible current sight, original gun readiness, turn flag and latest
initial pulse categories, starting speed within 30 and held Current fire
forecast within .035. Favor same demo. Rates are associations. Raw and
matched contrasts are Stop minus Hold. Current and Pace contrasts subtract
the forecast first. Series intervals hold predictions and matches fixed.
Strict excludes teams, tournament and map, Teams allows shared maps, Maps
excludes only the held map. These are overlapping development checks.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, load, norm
from elderberryview16 import events, wrap
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalbank16 import geometry


def data(d):
    t, raw = load()
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            parts.append(dict(f))
    ix = np.concatenate([p["ix"] for p in parts])
    idx = np.argsort(ix)[t["idx"]]
    np.testing.assert_array_equal(
        np.concatenate([p["kills"] for p in parts])[idx], np.c_[t["r"], t["tick"], t["i"], t["j"]]
    )
    a = np.concatenate([p["x"] for p in parts])[idx, :7].astype(float)
    np.testing.assert_allclose(a[:, [1, 3]], t["x"])
    del parts
    travel = norm(a[:, 3, :, :2] - a[:, 1, :, :2]) * 4
    speed = norm(a[:, 3, :, :2] - a[:, 2, :, :2]) * 8
    move = t["live"] & (np.arange(10) != t["i"][:, None]) & (travel >= 150) & (speed >= 150)
    valid = (a[:, :4, :, 5] > 0).all(1)
    print("incomplete eligible history", np.sum(move & ~valid))
    e, i = np.where(move & valid)
    for old in (2, 1, 0):
        missing = norm(a[:, old, :, :3]) == 0
        a[:, old][missing] = a[:, old + 1][missing]
    t.update(past=a[:, :4], e=e, actor=i)
    events(t, raw)
    quiet = t["own"][e, i, 1].sum(1) == 0
    for key in ("fire", "hurt", "deal", "death", "reply", "trade"):
        t[key] = t[key][quiet]
    e = e[quiet]
    i = i[quiet]
    t.update(e=e, actor=i, pose=a)
    home = i // 5 != t["i"][e] // 5
    live = (a[e, 6, i, 5] > 0) & (t["fire"] > 24) & (t["hurt"] > 24)
    t.update(live24=live, home=home)
    ev = np.unique(e[live])
    # Previous 32 ticks relative to +24. No observation later than +24.
    u = dict(
        r=t["r"][ev],
        tick=t["tick"][ev] + 24,
        i=t["i"][ev],
        past=a[ev][:, [2, 4, 5, 6]],
        x=a[ev][:, [4, 6]],
        e=np.searchsorted(ev, e[live]),
        actor=i[live],
    )
    events(u, raw)
    with_view = geometry(d, a[ev, 6:7], t["r"][ev], t["seconds"][ev, None] + 0.375)[:, 0]
    u.update(geom=with_view, roster=a[ev, 6, :, 5] > 0)
    return t, u


def kinematics(t):
    e, i = t["e"], t["actor"]
    x = t["pose"][e, :, i]

    def motion(a, b):
        return 8 * norm(x[:, b, :2] - x[:, a, :2])

    v0 = motion(2, 3)
    v1 = motion(3, 4)
    v2 = motion(4, 5)
    v3 = motion(5, 6)
    assert (v0 >= 150).all()
    stop = (v3 < 60) & t["live24"]
    hold = (v3 >= 150) & t["live24"]
    fire = t["fire"]
    deal = t["deal"]
    hurt = t["hurt"]
    death = t["death"]
    late = (fire < hurt) & (fire >= 88) & (fire <= 128)
    shot = (fire < hurt) & (fire > 24) & (fire <= 88) & t["live24"]
    gap = (t["fire"] > 24) & (t["hurt"] > 24)
    assert gap[t["live24"]].all()
    t.update(v0=v0, v1=v1, v2=v2, v3=v3, stop=stop, hold=hold, late=late)
    return dict(
        fast=shot & (fire <= 32),
        soon=shot & (fire <= 40),
        firsthalf=shot & (fire <= 56),
        stop=stop,
        hold=hold,
        stopfire=shot & stop,
        holdfire=shot & hold,
        fire=shot,
        late=late,
        danger=(hurt < deal) & (hurt <= 128),
        safe=(deal < hurt) & (death > 128) & (deal <= 128),
        reply=t["reply"] <= 128,
        death=death <= 128,
    )


def sight(geom, e, i):
    side = i[:, None] // 5 == np.arange(10) // 5
    individual = geom[e, i]
    seen = (individual[:, :, 3] > 0) & ~side
    shared = (
        (geom[e, :, :, 3] > 0)
        & side[:, :, None]
        & ~side[:, None, :]
        & (i[:, None, None] != np.arange(10)[None, :, None])
    )
    mine = seen.any(1)
    return np.c_[
        mine,
        seen.sum(1),
        (individual[:, :, 6] * seen).max(1),
        (individual[:, :, 7] * seen).max(1),
        shared.any((1, 2)),
        (shared & seen[:, None]).any((1, 2)),
    ]


def sound(src, e, i):
    a = src["sounds"][e, i]
    step = a[:, 0].any(-1)
    gun = a[:, 1].any(-1)

    def pulse(key):
        sec = a[:, key]
        return np.c_[sec[:, :2].any(-1), sec[:, :2, 0].any(1), sec[:, :2, 1:].any((1, 2)), sec[:, 2:].any((1, 2))]

    return pulse(0), pulse(1), step[:, :2].any(1), gun[:, :2].any(1)


def peer_index(e, home):
    g = e * 2 + home
    idx = np.argsort(g, kind="stable")
    pos = np.empty_like(idx)
    pos[idx] = np.arange(len(idx))
    next_k = np.roll(idx, -1)
    return np.where(g[next_k] == g[idx], next_k, idx[np.searchsorted(g[idx], g[idx])])[pos]


def matrix(blocks, seq):
    layout = {}
    start = 0
    for key, z in blocks.items():
        layout[key] = np.arange(start, start + z.shape[1])
        start += z.shape[1]
    x = np.column_stack(list(blocks.values())).astype(float)
    assert np.isfinite(x).all()
    return x, {key: np.concatenate([layout[k] for k in val.split()]) for key, val in seq.items()}


def design(t, u):
    e, i = t["e"], t["actor"]
    pose = t["pose"]
    p = pose[e, :, i]
    now = p[:, 3]
    home = t["home"]
    anchor = np.where(home, t["j"][e], t["i"][e])
    mark = pose[e, np.where(home, 1, 3), anchor, :3]
    friendly = i[:, None] // 5 == np.arange(10) // 5

    def shared(src, k, z, who):
        pos = pose[e[k], z]
        alt = (pos[:, :, 5] > 0) & friendly[k] & (i[k, None] != np.arange(10))
        gap = norm(pos[:, :, :3] - p[k, z, None, :3])
        close = np.exp(-gap / 600) * alt
        shots = src["own"][who, :, 1].sum(2)
        count = alt.sum(1)
        opp = (~friendly[k] & (pos[:, :, 5] > 0)).sum(1)
        return np.c_[count, opp, close.max(1), close.sum(1), ((shots > 0) * alt).sum(1), ((shots > 0) * close).max(1)]

    def state(z):
        me = p[:, z]
        theta = np.deg2rad(me[:, 3])
        rel = mark - me[:, :3]
        gap = norm(rel)
        face = (rel[:, 0] * np.cos(theta) + rel[:, 1] * np.sin(theta)) / np.maximum(1, gap)
        return np.c_[
            me[:, 5] / 100,
            me[:, 6] / 100,
            me[:, 7] / 5000,
            me[:, 8].clip(0, 30) / 30,
            me[:, 8] <= 0,
            me[:, 9:12],
            me[:, 14] > 0,
            abs(me[:, 4]) / 45,
            gap / 1200,
            np.exp(-gap / 500),
            face,
            face > 0.9,
            face * np.exp(-gap / 500),
        ]

    def turn(a, b):
        angle = wrap(p[:, b, 3] - p[:, a, 3])
        return np.c_[np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle)), abs(angle) / 60, abs(angle) > 12]

    initial = np.arange(len(e))
    ready = (t["weapon"][e, 1, i] != "") & (now[:, 8] > 0) & (now[:, 9] == 0)
    old = np.c_[
        np.ones(len(e)),
        home,
        i < 5,
        t["seconds"][e] / 90,
        now[:, 13],
        ready,
        state(3),
        shared(t, initial, 3, e),
        turn(0, 1),
        turn(1, 2),
        turn(2, 3),
    ]
    v = norm(p[:, 3, :2] - p[:, 1, :2]) * 4
    velocity = np.c_[
        v / 250,
        t["v0"] / 250,
        norm(p[:, 1, :2] - p[:, 0, :2]) / 60,
        norm(p[:, 2, :2] - p[:, 1, :2]) / 30,
        t["own"][e, i, 0].sum(1),
    ]
    screen = sight(t["geom"][:, 1], e, i)
    earlier = sight(t["geom"][:, 0], e, i)
    step, gun, hasstep, hasgun = sound(t, e, i)
    peer = peer_index(e, home)
    base = dict(state=np.c_[old, velocity, screen, earlier], step=step, gun=gun, other=np.c_[step[peer], gun[peer]])
    base["past"] = np.c_[step[:, 4], gun[:, 4]]
    base["recent"] = np.c_[hasstep, hasgun]
    initial_x = matrix(
        base,
        dict(
            recent="state recent",
            past="state past",
            base="state",
            cue="state step gun",
            peer="state other",
            gun="state gun",
            step="state step",
        ),
    )
    k = np.flatnonzero(t["live24"])
    a = u["e"]
    b = u["actor"]
    assert (i[k] == b).all()
    after = sight(u["geom"], a, b)
    freshstep, freshgun, _, _ = sound(u, a, b)
    recent = np.c_[
        state(6)[k],
        shared(u, k, 6, a),
        turn(3, 4)[k],
        turn(4, 5)[k],
        turn(5, 6)[k],
        turn(3, 6)[k],
        after,
        freshstep,
        freshgun,
    ]
    pre = np.c_[old, velocity, screen, earlier, step, gun][k]

    def braking(v0, v1, v2, v3):
        start = v0[k] / 250
        stop = v3[k] < 60
        change = (v0[k] - v3[k]) / 250
        return np.c_[
            v1[k] / 250,
            v2[k] / 250,
            v3[k] / 250,
            stop,
            v3[k] >= 150,
            change**2,
            start * change,
            stop * ready[k],
            stop * after[:, 0],
            change * abs(wrap(p[k, 6, 3] - p[k, 3, 3])) / 60,
        ]

    brake = braking(t["v0"], t["v1"], t["v2"], t["v3"])
    swap = peer_index(e[k], home[k])
    stale = braking(t["v0"], t["v0"], t["v1"], t["v2"])
    displaced = norm(p[k, 6, :2] - p[k, 3, :2]) / 90
    pace = np.c_[displaced, displaced < 0.35, displaced > 0.75]

    def align(s, g):
        cue = np.c_[s, g]
        return np.c_[
            cue * t["stop"][k, None], cue * t["hold"][k, None], cue * ((t["v0"][k] - t["v3"][k]) / 250)[:, None]
        ]

    sync = align(hasstep[k], hasgun[k])
    lag = align(step[k, 4], gun[k, 4])
    wrong = align(hasstep[k][swap], hasgun[k][swap])
    blocks = dict(
        pre=pre, current=recent, brake=brake, prior=stale, other=brake[swap], pace=pace, sync=sync, lag=lag, wrong=wrong
    )
    blocks.update(
        speed=brake[:, 2:4],
        window=np.c_[
            t["v1"][k] < 60,
            t["v2"][k] < 60,
            (t["v3"][k] < 60) & (t["v2"][k] >= 150),
            t["v2"][k] * after[:, 0] / 250,
            t["v3"][k] * after[:, 0] / 250,
            brake[:, 3] * after[:, 2],
            brake[:, 3] * after[:, 3],
            t["v3"][k] * after[:, 2] / 250,
        ],
    )
    forms = dict(
        speed="pre current speed",
        window="pre current brake window",
        frozen="pre",
        current="pre current",
        actual="pre current brake",
        prior="pre current prior",
        other="pre current other",
        pace="pre current pace",
        fine="pre current pace brake",
        sync="pre current pace brake sync",
        lag="pre current pace brake lag",
        wrong="pre current pace brake wrong",
    )
    t.update(
        step=hasstep,
        gun=hasgun,
        watch=screen[:, 0] > 0,
        latest=after[:, 0] > 0,
        ready=ready,
        peer=swap,
        turned=np.abs(wrap(p[k, 6, 3] - p[k, 3, 3])) >= 12,
    )
    return initial_x, matrix(blocks, forms)


def compare(d, t, y, mat, age, rows):
    x, forms = mat
    k = np.flatnonzero(t["live24"]) if age else np.arange(len(t["e"]))
    e = t["e"][k]
    r = t["r"][e]
    clock = t["tick"][e] + age
    targets = (
        ["fire", "fast", "soon", "firsthalf", "late", "safe", "danger", "reply", "death", "won"]
        if age
        else ["stop", "hold", "stopfire", "holdfire", "fire", "late", "danger", "safe", "won"]
    )
    targets.extend(["edge", "risk"])
    local = {key: y[key][k] for key in targets}
    if age:
        comparisons = [
            ("actual", "current"),
            ("actual", "other"),
            ("actual", "prior"),
            ("fine", "pace"),
            ("window", "actual"),
            ("speed", "current"),
            ("sync", "fine"),
            ("sync", "lag"),
            ("sync", "wrong"),
            ("current", "frozen"),
        ]
        selected = ["current", "actual", "sync"]
    else:
        comparisons = [("recent", "past"), ("cue", "base"), ("cue", "peer"), ("cue", "gun"), ("cue", "step")]
        selected = ["base", "cue"]
    for split, p in forecast(d, {"r": r}, x, forms, local):
        scopes = {"all": np.ones(len(k), bool)}
        if split == "strict":
            scopes.update(
                rescue=t["home"][k],
                support=~t["home"][k],
                cue=t["step"][k] | t["gun"][k],
                silent=~(t["step"][k] | t["gun"][k]),
            )
            if age:
                scopes.update(multiple=t["peer"] != np.arange(len(k)), offscreen=~t["latest"], ready=t["ready"][k])
        for scope, mask in scopes.items():
            stats = bootstrap(d, r[mask])
            for label, out in local.items():
                if label == "reply" and scope != "rescue":
                    continue
                if (scope != "all" or split != "strict") and label not in (
                    "fire",
                    "stop",
                    "stopfire",
                    "safe",
                    "reply",
                    "risk",
                ):
                    continue
                if scope == "support" and label == "reply":
                    continue
                for model, ref in comparisons:
                    score = p[model][label][mask]
                    actual = out[mask]
                    l = (actual - score) ** 2
                    base = (actual - p[ref][label][mask]) ** 2
                    rows.append(
                        dict(
                            test="brier",
                            age=age,
                            scope=scope,
                            split=split,
                            label=label,
                            model=model,
                            ref=ref,
                            n=mask.sum(),
                            hits=actual.sum(),
                            rate=actual.mean(),
                            pred=score.mean(),
                            brier=l.mean(),
                            baseline=base.mean(),
                            **stats(base - l),
                        )
                    )
        balance(d, t, k, local, p, age, split, rows)
        if split != "strict":
            continue
        if age:
            describe(d, t, k, p, local, rows)
            matched(d, t, k, p, local, rows)
        options = {"risk": [0.25, 0.40, 0.50], "fire": [0.15, 0.25, 0.35], "late": [0.08, 0.12], "safe": [0.15, 0.25]}
        if age:
            options.update(soon=[0.10, 0.25, 0.40])
        if not age:
            options.update(stop=[0.12, 0.20], stopfire=[0.02, 0.05])
        for label, cuts in options.items():
            for model in selected:
                prob = p[model][label]
                for cut in cuts:
                    ix = first(r, clock, prob, prob >= cut)
                    if len(ix) < 12:
                        continue
                    correct = local[label][ix]
                    lag = t["deal"] if label == "safe" else t["fire"]
                    wait = lag[k[ix[correct]]] - age if label != "stop" else np.full(correct.sum(), 24)
                    if label == "risk":
                        wait = np.minimum(t["deal"], t["hurt"])[k[ix[correct]]] - age
                        if model == "cue" and cut == 0.40:
                            for flag in [correct & (np.minimum(t["deal"], t["hurt"])[k[ix]] >= 64), ~correct]:
                                q = ix[flag & t["step"][k[ix]] & ~t["watch"][k[ix]]]
                                if len(q):
                                    j = q[prob[q].argmax()]
                                    u = k[j]
                                    print(
                                        "step r,tick,actor,p,shot,hpOut,hpIn",
                                        r[j],
                                        clock[j],
                                        t["actor"][u],
                                        prob[j],
                                        t["fire"][u],
                                        t["deal"][u],
                                        t["hurt"][u],
                                    )
                    rows.append(
                        dict(
                            test="calls",
                            age=age,
                            split=split,
                            label=label,
                            model=model,
                            cut=cut,
                            n=len(ix),
                            rounds=len(np.unique(r)),
                            hits=correct.sum(),
                            rate=correct.mean(),
                            pred=prob[ix].mean(),
                            lead=np.median(wait) / 64 if len(wait) else np.nan,
                            long=(wait >= 64).sum(),
                            safe=y["safe"][k[ix]].sum(),
                            danger=y["danger"][k[ix]].sum(),
                            brake=t["stop"][k[ix]].sum(),
                            hold=t["hold"][k[ix]].sum(),
                            **bootstrap(d, r[ix])(correct - prob[ix]),
                        )
                    )
                    if age and model == "actual" and label == "fire" and cut == 0.15:
                        for flag in [correct & (y["safe"][k[ix]]), ~correct]:
                            q = ix[flag & t["stop"][k[ix]] & (t["step"][k[ix]] | t["gun"][k[ix]])]
                            if len(q):
                                j = q[prob[q].argmax()]
                                u = k[j]
                                print(
                                    "example r,kill,actor,step,gun,start,end,view,p,shot,hpOut,hpIn",
                                    r[j],
                                    clock[j] - age,
                                    t["actor"][u],
                                    t["step"][u],
                                    t["gun"][u],
                                    t["v0"][u],
                                    t["v3"][u],
                                    t["latest"][j],
                                    prob[j],
                                    t["fire"][u],
                                    t["deal"][u],
                                    t["hurt"][u],
                                )


def describe(d, t, k, p, y, rows):
    e = t["e"][k]
    r = t["r"][e]
    cue = t["step"][k] | t["gun"][k]
    scopes = {
        "all": np.ones(len(k), bool),
        "step": t["step"][k],
        "gun": t["gun"][k],
        "silent": ~cue,
        "offscreen": cue & ~t["latest"],
        "ready": cue & t["ready"][k],
        "turn": cue & t["turned"],
        "steady": cue & ~t["turned"],
    }
    for scope, m in scopes.items():
        for label in ("fire", "soon", "safe", "danger", "death", "won"):
            a = m & t["stop"][k]
            b = m & t["hold"][k]
            if min(a.sum(), b.sum()) < 20:
                continue
            for ref in ["raw", "current", "pace"]:
                v = y[label].astype(float)
                if ref != "raw":
                    v -= p[ref][label]
                rows.append(
                    dict(
                        test="contrast",
                        age=24,
                        scope=scope,
                        label=label,
                        model="stop",
                        ref=ref,
                        n=a.sum(),
                        control_n=b.sum(),
                        rate=v[a].mean(),
                        control=v[b].mean(),
                        **contrast(d, r[a], r[b], v[a], v[b]),
                    )
                )


def contrast(d, r1, r2, v1, v2):
    m = pd.factorize(d.series.to_numpy()[np.r_[r1, r2]])[0]
    n = m.max() + 1
    rng = np.random.default_rng(16)
    draw = rng.multinomial(n, np.full(n, 1 / n), size=5000)

    def mean(g, v):
        return (draw @ np.bincount(g, v, minlength=n)) / (draw @ np.bincount(g, minlength=n)).clip(min=1)

    delta = mean(m[: len(v1)], v1) - mean(m[len(v1) :], v2)
    return dict(gain=v1.mean() - v2.mean(), low=np.quantile(delta, 0.025), high=np.quantile(delta, 0.975), series=n)


def balance(d, t, k, local, p, age, split, rows):
    e = t["e"][k]
    r = t["r"][e]
    any_hit = local["risk"]
    left = local["edge"]
    right = local["danger"]
    assert np.array_equal(left | right, any_hit) and not (left & right).any()
    tests = (
        [("cue", "base"), ("cue", "peer"), ("cue", "gun"), ("cue", "step")]
        if age == 0
        else [("actual", "current"), ("actual", "other"), ("sync", "fine")]
    )
    for count, scope in [(np.ones(len(e), bool), "all"), (any_hit, "exchange")]:
        stats = bootstrap(d, r[count])
        for key, ref in tests:

            def price(m, count=count, p=p):
                a = p[m]["edge"][count]
                b = p[m]["danger"][count]
                if count.all():
                    return a - b
                return (a + 0.005) / (a + b + 0.01)

            truth = (left.astype(float) - right)[count] if scope == "all" else left[count]
            prediction = price(key)
            loss = (prediction - truth) ** 2
            other = (price(ref) - truth) ** 2
            rows.append(
                dict(
                    test="direction",
                    age=age,
                    scope=scope,
                    split=split,
                    label="net" if scope == "all" else "given",
                    n=count.sum(),
                    model=key,
                    ref=ref,
                    pred=prediction.mean(),
                    rate=truth.mean(),
                    brier=loss.mean(),
                    baseline=other.mean(),
                    **stats(other - loss),
                )
            )
    if age == 0 and split == "strict":
        fresh = t["step"][k]
        for name, s in [("step", fresh), ("gun", t["gun"][k]), ("silent", ~(fresh | t["gun"][k]))]:
            for key in ("stop", "stopfire", "fire", "danger", "safe", "risk", "edge"):
                a = local[key][s]
                pred = p["base"][key][s]
                rows.append(
                    dict(
                        test="opening",
                        age=0,
                        scope=name,
                        label=key,
                        n=s.sum(),
                        rate=a.mean(),
                        pred=pred.mean(),
                        hits=a.sum(),
                        **bootstrap(d, r[s])(a - pred),
                    )
                )


def matched(d, t, k, p, y, rows):
    e = t["e"][k]
    r = t["r"][e]
    # Compare otherwise similar actors. Conditions and scores are available
    # at the later pause. No outcome matching. Non-reused actor-clock rows.
    same = t["actor"][k] // 5
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    marker = t["home"][k]
    cue = t["step"][k].astype(int) + 2 * t["gun"][k].astype(int)
    group = np.column_stack([same, marker, t["latest"], t["ready"][k], t["turned"], cue])
    b = np.flatnonzero(t["hold"][k])
    score = p["current"]["fire"]
    v = t["v0"][k]
    edges = []
    for a in np.flatnonzero(t["stop"][k]):
        cand = b[(r[a] != r[b]) & (np.abs(score[b] - score[a]) <= 0.035) & (abs(v[a] - v[b]) <= 30)]
        cand = cand[(group[a] == group[cand]).all(1)]
        cost = abs(score[cand] - score[a]) / 0.035 + abs(v[cand] - v[a]) / 30 + 0.5 * (demo[a] != demo[cand])
        edges.extend(zip(cost, np.repeat(a, len(cand)), cand, strict=True))
    used = set()
    pairs = []
    for _, a, b in sorted(edges):
        if a in used or b in used:
            continue
        pairs.append((a, b))
        used.update((a, b))
    a, b = np.asarray(pairs).T
    for name, eligible in [("all", np.ones(len(a), bool)), ("pulse", cue[a] > 0)]:
        l = a[eligible]
        j = b[eligible]
        for key, val in dict(**y, expected=score, start=v).items():
            left = val[l].astype(float)
            right = val[j].astype(float)
            rows.append(
                dict(
                    test="matched",
                    age=24,
                    scope=name,
                    model="stop",
                    ref="hold",
                    label=key,
                    n=len(l),
                    rate=left.mean(),
                    control=right.mean(),
                    **contrast(d, r[l], r[j], left, right),
                )
            )


def main():
    d = development()[0]
    t, u = data(d)
    y = kinematics(t)
    y["edge"] = (t["deal"] <= 128) & (t["deal"] < t["hurt"])
    y["risk"] = y["edge"] | y["danger"]
    y["won"] = (t["actor"] < 5) == d.win.to_numpy()[t["r"][t["e"]]]
    old, late = design(t, u)
    rows = []
    compare(d, t, y, old, 0, rows)
    compare(d, t, y, late, 24, rows)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "foxgloveview.csv", index=False, float_format="%.8f")
    print(
        frame.query("scope=='all' and label=='fire' and test=='brier' and split=='strict'")[
            ["age", "model", "ref", "n", "hits", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        frame.query("label=='fire' and model=='actual' and test=='calls'")[
            ["cut", "n", "hits", "pred", "rate", "lead", "long", "brake", "hold"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
