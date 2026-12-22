"""Monazite. Which teammate will join or face their own fight?

Development-only spectator study before a shooting sequence. On every
regular preplant pause where both teams have >=2 alive, require the
last 64 ticks to contain no gunshot or positive opposing HP damage by
any player. Choose a potential K-L contest from the current positions
and aim, once per pause. On each side K's nearest living teammate M
is the potential helper. No restrictions on future survival, movement,
engagement, or who fires. Both sides count equally.

Primary fixed before fitting. Predict M's first opposing gun damage
to or from any opponent through +192. Five states are M hits L, L hits M,
M hits a different opponent, another opponent hits M, none. If any
player fires a gun or participates in opposing damage in +1..63, also
score none. Distinct tied directions count as none. Demand one second
of lead before the first global action, without filtering those early
failures. Strict summed Brier for Path versus Current. Path adds clipped,
aim- and smoke-aware joint extrapolations through one second between
M and other opponents. Both know current static, team, equipment and
recent cues and full geometry for the proposed K-L and M-L contests.

All scores are per helper opportunity with none retained. Global is
the primary. Personal checks both participants instead of all ten,
Half requires 32 ticks and Raw has no lead requirement. The labels
allow other action after their lead window, even before M is hit.
A gun must deal positive enemy damage. Opposing HP of any type and
a gun discharge break quiet. Death through +320 or round end is Lost
for M, and Death if also globally quiet through +63. Danger combines
Death with M first exchanging with someone besides L. Safe requires
a qualifying exchange and M survival. Trade requires quiet, L killing
K then M killing L with guns within 128 ticks, M surviving to +320
or round end. Reinforce requires quiet, K survival and M killing L.
Convert is M surviving and shooting down the first contact opponent
after a qualifying exchange. Win scores M's team without a lead filter.
Active, Early_join, Early_other sum five-way probabilities. Action,
Join and Other refit binary probabilities separately.

Focus knows K-L and M-L projections. Current adds M's competitive
threats plus potential lateral probes. Path adds those opponents'
Triggerpath and Edgeboard joint movements from the observed prefix.
Use clipped horizontal paths and frozen gaze. Triggerpath tests
against walls and a current ellipsoid smoke model, Edgeboard also
checks turns using walls alone. These are speculative opportunities.
Wrong uses K for the extra M terms, Reverse reverses translation.
Competition combines both players' paths and other-fight interactions.
Timing and downstream analyses are exploratory development comparisons.

Unguarded is Competition on Raw. Independent multiplies this by
the probability of global quiet. Pooled instead learns quiet given
a Raw event, Role splits this by L vs other opponent. Swap exchanges
those two factors, Mirror uses the other side's factors. Inside fits
conditional contact on quiet training clocks. Delay weights Inside
by estimated silence. Beats factors quiet in two stages at +32,+64,
Quarters at +16,+32,+48,+64. Still applies Beats to Current features.
Blend averages Beats and Role. Every factor is estimated using training
clocks only. Ridge penalty 40 for full outcomes, 20 or 24 for timing,
clip then normalize five-state blocks. Strict excludes held teams,
event and map. Teams excludes teams and event. Maps excludes map.
Overlapping refits. Resample whole series at fixed forecasts for gain
in Brier. First is the earliest qualifying pause per round. Fresh has
no action in the stored earlier round history.

Pricing uses the same Competition predictors, with offsets for the
four contact states, earlier activity, or neither. Fit those offsets
using only the training observations, then integrate over the six
hypothetical states, enforcing logical support. Stationary uses Still's
distribution. Swapped exchanges join vs other, Reversed exchanges
direction probabilities. Direct fits terminal labels on Competition.

Calls use the highest score on the earliest qualifying pause in each
round. Budget100 and Priced100 tune thresholds retrospectively without
outcomes for 100 distinct rounds. Lead to first global action and
damage to first M gun hit are medians in seconds among successes.
Timing on death calls is capped at tick 321 if no action. Too_fast
includes every global lead failure. Early counts otherwise eligible
events missed for lead. For other-opponent calls, Named also locates
the correct opponent by strongest projected threat or opportunity
(static for Current and Still). Directed adds correct first damage
direction. Examples print one-based slots K,L,M, guessed and actual
opponent, lead and hit delay in ticks at 64 Hz. No hit is 193,
absent five-second events 999.

The helper is a prespecified potential role, not an observed choice.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from garnetcue16 import stats
from history16 import OUT, development
from onyxcue16 import alerts
from peonycue16 import slot
from variscitecue16 import landmarks
from varisciteview16 import ridge


def observe(r):
    group, tick = landmarks(r)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    _, _, a, b, gun, kind, hp = raw.T
    active = ((a >= 0) & (gun == 1) & (kind == 2)) | ((kind == 0) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5))
    raw = raw[active | (kind == 1)]
    lo, hi = np.searchsorted(raw[:, 0], [group, group + 1])
    count = hi - lo
    row = np.repeat(np.arange(len(r)), count)
    idx = np.arange(len(row)) + (lo - count.cumsum() + count)[row]
    dt = raw[idx, 1] - tick[row]
    a, b, gun, kind = raw[idx, 2:6].T

    def when(mask, key=None):
        use = (dt > 0) & (dt <= 320) & mask
        time = np.full(len(r) if key is None else (len(r), 10), 999, np.int16)
        which = row[use] if key is None else (row[use], key[use])
        np.minimum.at(time, which, dt[use])
        return time

    history = np.full(len(r), -9999)
    prev = (kind != 1) & (dt <= 0)
    np.maximum.at(history, row[prev], dt[prev])
    onset = when(kind != 1)
    shot = when(kind == 2, a)
    death = when((kind == 1) & (b >= 0), b)
    first = np.minimum(when(kind != 1, a), when(kind == 0, b))
    np.testing.assert_array_equal(onset, first.min(1))
    kill = np.full((len(r), 10, 10), 999, np.int16)
    fatal = (kind == 1) & (gun == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (dt > 0) & (dt <= 320)
    np.minimum.at(kill, (row[fatal], a[fatal], b[fatal]), dt[fatal])
    return dict(r=group, tick=tick, history=history, lead=onset, shot=shot, death=death, kill=kill, first=first)


def load():
    d, h = development()[:2]
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        r = f["r"]
        damage = f["time"].astype(int)
    u = observe(r)
    live = h[r, -1, :, 5] > 0
    quiet = (u["history"] <= -64) & (live[:, :5].sum(1) >= 2) & (live[:, 5:].sum(1) >= 2)
    use = np.flatnonzero(quiet)
    nq = len(use)
    print("counts", len(r), nq, flush=True)
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        features = {key: f[key][use] for key in ["state", "cue", "side", "valid", "forward", "reverse"]}
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        features.update(x=f["x"][use], back=f["back"][use])
    # One contested pair chosen without looking ahead, symmetric across sides.
    s = features["state"][:, :25]
    near = s[:, :, 0]
    front = np.maximum(s[:, :, 2], s[:, :, 3])
    line = np.maximum(s[:, :, 9], s[:, :, 10])
    rank = near * (0.4 + 0.6 * front) + 0.45 * line * (0.4 + 0.6 * front)
    chosen = rank.argmax(1)
    t, ct = chosen // 5, chosen % 5 + 5
    a = np.repeat(np.arange(nq), 2)
    z = use[a]
    k = np.column_stack([t, ct]).ravel()
    l = np.column_stack([ct, t]).ravel()
    q = np.arange(len(k))
    snap = h[r[z], -1]
    sides = np.arange(10) // 5
    alternate = live[z] & (k[:, None] // 5 == sides) & (k[:, None] != np.arange(10))
    dist = np.linalg.norm(snap[:, :, :3] - snap[q, k, None, :3], axis=-1)
    m = np.where(alternate, dist, 1e9).argmin(1)
    assert alternate[q, m].all()
    assert (live[z, k] & live[z, l]).all()
    assert not snap[:, :, 13].any()
    enemy = (l[:, None] // 5) * 5 + np.arange(5)
    opp = live[z[:, None], enemy] & (enemy != l[:, None])
    assert opp.any(1).all()
    rr = r[z]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[rr]
    _, ix, group = np.unique(demo, return_index=True, return_inverse=True)
    arena = d.iloc[rr[ix]]["map"].to_numpy()
    folds = dict(
        strict=list(partners(d, rr[ix], 0, "both", True)),
        teams=list(partners(d, rr[ix], 0, "both", False)),
        maps=[(arena != name, arena == name) for name in np.unique(arena)],
    )
    for plans in folds.values():
        assert all(tr.any() and not (tr & te).any() for tr, te in plans)
        assert np.all(np.stack([te for tr, te in plans]).sum(0) == 1)
    details = {key: v[z] for key, v in u.items()}
    return dict(
        **details,
        frame=d.iloc[rr].reset_index(drop=True),
        absolute=rr,
        win=d.win.to_numpy(bool)[rr] == (k < 5),
        a=a,
        q=q,
        k=k,
        l=l,
        m=m,
        enemy=enemy,
        opp=opp,
        space=dist[q, m],
        live=live[z],
        snap=snap,
        damage=damage[z],
        folds=folds,
        group=group,
    ), features


def labels(u):
    k, l, m, q, enemy = [u[key] for key in ["k", "l", "m", "q", "enemy"]]
    t = u["damage"]
    fo = t[q[:, None], m[:, None] * 5 + enemy % 5]
    fi = t[q[:, None], enemy * 5 + m[:, None] % 5]
    pair = np.c_[fo, fi]
    low = pair.min(1)
    unique = (low <= 192) & ((pair == low[:, None]).sum(1) == 1)
    hit = pair.argmin(1)
    who = enemy[q, hit % 5]
    role = np.where(unique, 2 * (who != l) + (hit >= 5), 4)
    assert u["live"][q[unique], who[unique]].all()
    any_action = u["lead"]
    assert np.all(any_action[unique] <= low[unique])
    personal = np.minimum(u["first"][q, m], u["first"][q, who])
    assert np.all(personal[unique] <= low[unique])
    result = dict()
    for name, valid in [
        ("global", any_action >= 64),
        ("personal", personal >= 64),
        ("half", any_action >= 32),
        ("raw", any_action >= 1),
    ]:
        result[name] = np.where(valid, role, 4)
    good = result["global"] != 4
    other = good & (who != l)
    out = good & (hit < 5)
    h = u["kill"]
    died = u["death"][q, m] <= 320
    companion = u["death"][q, k] <= 320
    alive_k = ~companion
    safe = good & ~died
    allowed = any_action >= 64
    traded = (h[q, l, k] < h[q, m, l]) & (h[q, m, l] <= 320) & (h[q, m, l] <= h[q, l, k] + 128)
    extra = dict(
        action=good,
        other=other,
        join=good & ~other,
        out=out,
        hurt=good & ~out,
        danger=other & died,
        safe=safe,
        convert=good & (h[q, m, who] <= 320) & ~died,
        death=allowed & died,
        k_dead=allowed & companion,
        both=allowed & died & companion,
        trade=allowed & traded & ~died,
        lost=died,
        reinforce=allowed & (h[q, m, l] <= 320) & alive_k,
        win=u["win"],
    )
    u.update(local=personal, who=who, role=role, wait=low, clean=good)
    return np.column_stack([np.eye(5)[j] for j in result.values()] + list(extra.values())), list(result), list(extra)


def design(u, f):
    q, k, l, m, a = [u[name] for name in ["q", "k", "l", "m", "a"]]
    enemy = u["enemy"]
    n = u["opp"]
    side = np.arange(10) // 5 == k[:, None] // 5
    h = u["snap"]

    # Pair features use order source*5 + opponent-within-team slot.
    def fixed(p, t):
        edge = p * 5 + t % 5
        link = np.minimum(p, t) * 5 + np.maximum(p, t) - 5
        s = f["state"][a, edge]
        c = f["cue"][a, edge]
        step = f["side"][a, edge]
        g = f["x"][a, link]
        assert (s[:, 0] > 0).all()
        return np.c_[
            s[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]],
            c[:, [4, 5, 8, 9]],
            step[:, [2, 3, 4, 5]],
            g[:, [0, 1, 2, 3, 4, 5, 7, 8]],
        ]

    def roll(w):
        return np.where(n, w, 0).max(1)

    sm = f["state"][a[:, None], m[:, None] * 5 + enemy % 5]
    now = f["side"][a[:, None], m[:, None] * 5 + enemy % 5]
    cue = f["cue"][a[:, None], m[:, None] * 5 + enemy % 5]
    view = roll(np.maximum(sm[:, :, 13], sm[:, :, 14]))
    u["hidden"] = view == 0
    u["clear"] = ~f["state"][:, :, 13].any(1)[a]

    def resource(t):
        live = t & u["live"]
        return np.c_[
            live.sum(1),
            np.sum(h[:, :, 5] * live, 1) / 100,
            np.sum(h[:, :, 7] * live, 1) / 5000,
            np.sum(h[:, :, 6] * live, 1) / 100,
        ]

    prior = u["frame"].seconds.to_numpy() / 100
    distance = np.exp(-u["space"] / 500)
    yaw = np.cos(np.deg2rad(h[q, m, 3] - h[q, k, 3]))
    global_now = f["state"][a, :25]
    global_line = f["x"][a]
    hot = global_now[:, :, 0] * np.maximum(global_now[:, :, 2], global_now[:, :, 3])
    broad = np.c_[
        hot.max(1),
        hot.sum(1),
        global_now[:, :, 9:11].max((1, 2)),
        global_now[:, :, 13:15].max((1, 2)),
        global_now[:, :, 9:11].sum((1, 2)).clip(0, 5),
        global_line[:, :, 2].max(1),
        global_line[:, :, 4].max(1),
        global_line[:, :, 3].sum(1),
        global_line[:, :, 5].max(1),
        global_line[:, :, 8].max(1),
    ]
    front = fixed(k, l)
    direct = fixed(m, l)
    possession = np.c_[
        np.ones(len(a)),
        prior,
        k < 5,
        distance,
        yaw,
        distance * yaw,
        resource(side),
        resource(~side),
        np.minimum(-u["history"], 512) / 512,
        (u["history"] < -3200),
        broad,
        front,
        direct,
    ]
    controls = np.column_stack(
        [roll(sm[:, :, j]) for j in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 19, 21, 23, 25]]
        + [roll(cue[:, :, j]) for j in [4, 5, 8, 9]]
        + [roll(now[:, :, j]) for j in [0, 1, 2, 3, 4, 5, 6]]
    )
    current = np.c_[possession, controls]

    def path(p, reverse=False):
        pair = p[:, None] * 5 + enemy % 5
        link = np.minimum(p[:, None], enemy) * 5 + np.maximum(p[:, None], enemy) - 5
        simultaneous = f["back" if reverse else "x"][a[:, None], link]
        steer = f["reverse" if reverse else "forward"][a[:, None], pair]
        s = f["state"][a[:, None], pair]
        free = simultaneous[:, :, 2]
        aim = simultaneous[:, :, 4]
        side = steer[:, :, 1]
        alignment = np.maximum(s[:, :, 2], s[:, :, 3])
        if p is m and not reverse:
            u["opening"] = roll(free) > 0
            u["new"] = u["opening"] & u["hidden"]
            u["opponent"] = enemy[
                q, np.where(n, aim + 0.2 * free + 0.12 * side + 0.06 * alignment + 0.06 * s[:, :, 0], -1).argmax(1)
            ]
        return np.column_stack(
            [roll(simultaneous[:, :, j]) for j in range(1, 10)]
            + [roll(steer[:, :, j]) for j in range(8)]
            + [
                roll(free * s[:, :, 2]),
                roll(free * s[:, :, 3]),
                roll(free * s[:, :, 0]),
                roll(aim * s[:, :, 0]),
                roll(aim * s[:, :, 16]),
                roll(aim * s[:, :, 17]),
                roll(side * alignment),
                roll(side * s[:, :, 3]),
                np.log1p(30 * roll(aim)),
                np.log1p(30 * roll(free * alignment)),
                np.log1p(30 * roll(side * alignment)),
            ]
        )

    lin = path(m)
    extra = path(k)

    def interact(p):
        return np.c_[
            p[:, 1] * broad[:, 6],
            p[:, 3] * broad[:, 6],
            p[:, 1] * front[:, -5],
            p[:, 3] * distance,
            p[:, 2] * direct[:, -5],
            p[:, 10] * broad[:, 7],
            p[:, 1] * broad[:, 2],
            p[:, 10] * broad[:, 2],
        ]

    rival = sm[:, :, 0] * np.maximum(sm[:, :, 2], sm[:, :, 3])
    u["static_opponent"] = enemy[q, np.where(n, rival + 0.3 * np.maximum(sm[:, :, 9], sm[:, :, 10]), -1).argmax(1)]
    # Current includes aggregate global projections of the nearest contest.
    # Competition adds conditional controls for that contest vs the helper.
    return dict(
        focus=possession,
        current=current,
        path=np.c_[current, lin],
        reverse=np.c_[current, path(m, True)],
        wrong=np.c_[current, extra],
        competition=np.c_[current, lin, extra, interact(lin), interact(extra)],
    )


def fit(u, forms, y):
    bank = {name: {} for name in u["folds"]}
    full = np.ones(len(y), bool)

    def run(x, y, selected, penalty):
        assert np.isfinite(x).all()
        return ridge(np.ascontiguousarray(x, dtype=float), y, selected, u["group"], u["folds"], penalty, True)

    for name, x in forms.items():
        out = run(x, y, full, 40)
        for panel, p in out.items():
            p = p.clip(0.00001, 0.99999)
            for j in range(0, 20, 5):
                block = p[:, j : j + 5]
                block /= block.sum(1, keepdims=True)
            bank[panel][name] = p

    # Infer entry into a fight first, then survival of a quiet interval
    # given such a fight. Or impose the quiet interval first, then ask
    # whether a fight would be expected if it were reached.
    valid = u["lead"] >= 64
    half = u["lead"] >= 32
    raw = u["role"] < 4
    join = u["role"] < 2
    separate = raw & ~join
    # The opponent's helper at this exact pause is known, even if
    # neither side eventually shoots. The inputs also include geometry
    # against the front player but no future shot flags or ordering.
    flip = np.arange(len(y)) ^ 1
    assert np.all(u["r"][flip] == u["r"]) and np.all(u["tick"][flip] == u["tick"])
    assert np.all(u["k"][flip] == u["l"])
    ys = np.column_stack([valid, half])
    x = forms["competition"]
    gates = run(x, ys, full, 24)
    wait = run(x, ys, half, 24)
    rates = run(x, y[:, :5], valid, 40)
    among = run(x, ys, raw, 20)
    common = run(x, ys, join, 20)
    parallel = run(x, ys, separate, 20)
    # Quiet windows begin at +1, +16, +32 and +48. Delay through +63.
    lengths = [16, 32, 48, 64]
    periods = [
        run(x, (u["lead"] >= end)[:, None].astype(float), u["lead"] >= start, 24)
        for start, end in zip([1, 16, 32, 48], lengths, strict=True)
    ]
    earlier = forms["current"]
    pre0 = run(earlier, ys, full, 24)
    pre1 = run(earlier, ys, half, 24)
    still = run(earlier, y[:, :5], valid, 40)
    for panel, models in bank.items():
        p = models["competition"]
        entry = p[:, 15:19]
        now = gates[panel].clip(0.001, 0.999)
        beat = wait[panel].clip(0.001, 0.999)
        dist = rates[panel].clip(0.00001, 0.99999)
        dist /= dist.sum(1, keepdims=True)
        pooled = among[panel][:, 0].clip(0.001, 0.999)
        face = common[panel][:, 0].clip(0.001, 0.999)
        alt = parallel[panel][:, 0].clip(0.001, 0.999)
        true = np.column_stack([face, face, alt, alt])

        def pack(raw):
            assert np.all(raw.sum(1) <= 1 + 1e-7)
            return np.c_[raw, 1 - raw.sum(1)]

        models["unguarded"] = p[:, 15:20]
        models["inside"] = dist
        models["independent"] = pack(entry * now[:, :1])
        models["pooled"] = pack(entry * pooled[:, None])
        models["role"] = pack(entry * true)
        models["swap"] = pack(entry * (true[:, ::-1]))
        models["mirror"] = pack(entry * true[flip])
        models["delay"] = pack(dist[:, :4] * now[:, :1])
        models["beats"] = pack(dist[:, :4] * (now[:, 1:2] * beat[:, :1]))
        models["blend"] = (models["beats"] + models["role"]) / 2
        models["guard"] = now[:, 1] * beat[:, 0]
        models["guard4"] = np.prod(np.stack([one[panel][:, 0].clip(0.001, 0.999) for one in periods]), 0)
        models["quarters"] = pack(dist[:, :4] * models["guard4"][:, None])
        stationary = still[panel].clip(0.00001, 0.99999)
        stationary /= stationary.sum(1, keepdims=True)
        models["guard_still"] = pre0[panel][:, 1].clip(0.001, 0.999) * pre1[panel][:, 0].clip(0.001, 0.999)
        models["still"] = pack(stationary[:, :4] * models["guard_still"][:, None])
    return bank


def prices(u, y, binary, forms, bank):
    # Refit on all training opportunities. Only labels within a training
    # fold enter sufficient statistics, with predictions constructed
    # from the hypothetical state assignment on every test clock.
    x = forms["competition"].astype(float)
    lead = u["lead"]
    selected = ["danger", "safe", "death", "k_dead", "trade", "lost", "reinforce", "win", "both"]
    obs = y[:, [binary.index(key) + 20 for key in selected]]
    profile = u["snap"][u["q"][:, None], np.column_stack([u[k] for k in ["m", "k", "l"]])]
    traits = np.c_[
        np.ones(len(y)) * 3,
        (profile[:, :, 5] / 100 - 0.5),
        (profile[:, :, 7] / 5000 - 0.5),
        np.exp(-u["space"] / 500) - 0.5,
    ]
    # Add head/target role offsets and role-dependent resource effects.
    indicator = np.c_[y[:, :4], lead < 64]
    block = (indicator[:, :, None] * traits[:, None, :]).reshape(len(y), -1)
    extended = np.c_[x, block]
    num = int(u["group"].max()) + 1
    order = np.argsort(u["group"], kind="stable")
    groups = np.split(order, np.searchsorted(u["group"][order], np.arange(1, num)))
    xx = np.stack([extended[j].T @ extended[j] for j in groups])
    xy = np.stack([extended[j].T @ obs[j] for j in groups])
    reg = np.eye(extended.shape[1]) * 40
    reg[0, 0] = 0
    results = {}
    for split, folds in u["folds"].items():
        steps = np.zeros((len(y), 6, len(selected)))
        for tr, te in folds:
            w = np.linalg.solve(xx[tr].sum(0) + reg, xy[tr].sum(0))
            test = te[u["group"]]
            cut = x.shape[1]
            base = x[test] @ w[:cut]
            extra = (traits[test] @ w[cut:].reshape(5, -1, len(selected))).transpose(1, 0, 2)
            steps[test, :5] = base[:, None] + extra
            steps[test, 5] = base
        assert np.isfinite(steps).all()
        # Logical constraints on the quiet and role-specific outcomes.
        steps = steps.clip(0.00001, 0.99999)
        for j, name in enumerate(selected):
            if name not in ["lost", "win"]:
                steps[:, 4, j] = 0
            if name == "safe":
                steps[:, 5, j] = 0
            if name == "danger":
                steps[:, :2, j] = 0
                steps[:, 5, j] = 0
        panel = bank[split]
        base = panel["competition"]
        values = dict(direct=base[:, [binary.index(key) + 20 for key in selected]])
        for policy in ["beats", "quarters", "stationary", "swapped", "reversed"]:
            if policy == "stationary":
                distribution = panel["still"]
                guard = panel["guard_still"]
            else:
                distribution = panel["quarters" if policy == "quarters" else "beats"]
                guard = panel["guard4" if policy == "quarters" else "guard"]
            first = distribution[:, :4]
            if policy == "swapped":
                first = first[:, [2, 3, 0, 1]]
            if policy == "reversed":
                first = first[:, [1, 0, 3, 2]]
            prob = np.c_[first, 1 - guard, guard - first.sum(1)]
            assert prob.min() > -1e-7
            np.testing.assert_allclose(prob.sum(1), 1)
            values[policy] = (prob[:, :, None] * steps).sum(1)
        results[split] = values
    rows = []
    for split, values in results.items():
        for a, b in [
            ("beats", "direct"),
            ("quarters", "direct"),
            ("beats", "stationary"),
            ("beats", "swapped"),
            ("beats", "reversed"),
        ]:
            for j, name in enumerate(selected):
                p = values[a][:, j]
                old = (values[b][:, j] - obs[:, j]) ** 2
                err = (p - obs[:, j]) ** 2
                gain = old - err
                rows.append(
                    dict(
                        test=name,
                        subset="pricing",
                        model=a,
                        ref=b,
                        split=split,
                        n=len(y),
                        events=obs[:, j].sum(),
                        rate=obs[:, j].mean(),
                        expected=p.mean(),
                        gain=gain.mean(),
                        err=err.mean(),
                        prev=old.mean(),
                        **stats(u["frame"], gain),
                    )
                )
    death = u["death"][u["q"], u["m"]]
    for name in ["death", "danger"]:
        j = selected.index(name)
        for model in ["direct", "beats", "stationary", "quarters"]:
            p = results["strict"][model][:, j]
            for level in [0.05, 0.1, 0.15, 0.2, budget(u, p)]:
                ix = alerts(u, 0, p >= level, p)
                if len(ix) < 5:
                    continue
                hit = ix[obs[ix, j] == 1]
                timing = u["lead"][hit]
                row = dict(
                    test=name,
                    subset="priced100" if level == budget(u, p) else "priced",
                    model=model,
                    split="strict",
                    threshold=level,
                    n=len(ix),
                    events=len(hit),
                    rate=len(hit) / len(ix),
                    expected=p[ix].mean(),
                    dead=(death[ix] <= 320).sum(),
                    too_fast=(u["lead"][ix] < 64).sum(),
                    early=((u["lead"][ix] < 64) & (death[ix] <= 320)).sum(),
                )
                if len(hit):
                    row.update(lead=np.median(timing.clip(max=321)) / 64, death_time=np.median(death[hit]) / 64)
                rows.append(row)
    return pd.DataFrame(rows)


def budget(u, p):
    # Retrospective threshold over development round peaks. With no
    # ties the earliest crossing yields exactly one alert for 100 rounds.
    code = pd.factorize(u["r"])[0]
    top = np.zeros(code.max() + 1)
    np.maximum.at(top, code, p)
    return np.partition(top, -100)[-100]


def score(u, y, tasks, binary, bank):
    rows = []
    first = np.unique(u["r"], return_index=True)[1]
    sub = dict(
        all=u["q"] >= 0,
        first=np.isin(u["q"] // 2, first // 2),
        fresh=u["history"] == -9999,
        close=u["space"] <= 350,
        far=u["space"] > 350,
        hidden=u["hidden"],
        emerge=u["new"],
        clear=u["clear"],
    )
    pairs = [
        ("current", "focus"),
        ("path", "current"),
        ("path", "wrong"),
        ("path", "reverse"),
        ("competition", "path"),
        ("competition", "current"),
    ]
    extra = [
        ("role", "competition"),
        ("role", "unguarded"),
        ("role", "independent"),
        ("role", "swap"),
        ("role", "mirror"),
        ("role", "pooled"),
        ("beats", "competition"),
        ("beats", "inside"),
        ("beats", "delay"),
        ("blend", "competition"),
        ("beats", "still"),
        ("quarters", "beats"),
        ("blend", "current"),
        ("beats", "current"),
    ]
    for panel, models in bank.items():
        for a, b in pairs + extra:

            def test(name, obs, p, prev, kind="event", panel=panel, a=a, b=b):
                if (
                    name != "global"
                    and panel != "strict"
                    and name not in ["early_other", "action", "danger", "raw", "lost", "win"]
                ):
                    return
                current = (p - obs) ** 2
                old = (prev - obs) ** 2
                if kind == "five":
                    current = current.sum(1)
                    old = old.sum(1)
                    obs = 1 - obs[:, 4]
                    p = 1 - p[:, 4]
                else:
                    p = p.ravel()
                    obs = obs.ravel()
                for scope, m in sub.items():
                    if scope != "all" and (
                        panel != "strict"
                        or name not in ["global", "early_other"]
                        or (a, b) not in [("path", "current"), ("role", "competition"), ("beats", "competition")]
                    ):
                        continue
                    gap = old[m] - current[m]
                    rows.append(
                        dict(
                            test=name,
                            model=a,
                            ref=b,
                            split=panel,
                            subset=scope,
                            n=m.sum(),
                            events=obs[m].sum(),
                            rate=obs[m].mean(),
                            expected=p[m].mean(),
                            err=current[m].mean(),
                            prev=old[m].mean(),
                            gain=gap.mean(),
                            **stats(u["frame"][m], gap),
                        )
                    )

            p, base = models[a], models[b]
            for j, name in enumerate(tasks):
                if j and (a, b) in extra:
                    continue
                cols = slice(5 * j, 5 * j + 5)
                test(name, y[:, cols], p[:, cols], base[:, cols], "five")
            for label, select in [("early_other", slice(2, 4)), ("early_join", slice(0, 2)), ("active", slice(0, 4))]:
                test(label, y[:, select].sum(1), p[:, select].sum(1), base[:, select].sum(1))
            if (a, b) in pairs:
                for j, name in enumerate(binary):
                    test(name, y[:, 20 + j], p[:, 20 + j], base[:, 20 + j])
    return pd.DataFrame(rows)


def calls(u, bank):
    rows = []
    m = u["m"]
    lead = u["lead"]
    clean = u["clean"]
    alt = u["role"] >= 2

    def show(idx, score, reference, target):
        rank = idx[np.argsort((score - reference)[idx])[::-1]]
        for mask in [
            target & (u["death"][u["q"], m] <= 320),
            target & (u["death"][u["q"], m] > 320),
            (u["role"] < 4) & (lead < 64),
            u["role"] == 4,
        ]:
            for j in rank[mask[rank]][:1]:
                rec = u["frame"].iloc[j]
                print(
                    "case",
                    rec.demo,
                    rec["round"],
                    u["r"][j],
                    u["tick"][j],
                    rec.seconds,
                    *[slot(u[key][j]) for key in ["k", "l", "m", "opponent"]],
                    slot(u["who"][j] if u["role"][j] != 4 else -1),
                    "chance",
                    round(reference[j], 3),
                    round(score[j], 3),
                    "out",
                    round(bank["strict"]["blend"][j, 2], 3),
                    "in",
                    round(bank["strict"]["blend"][j, 3], 3),
                    "role",
                    u["role"][j],
                    "first",
                    lead[j],
                    "hit",
                    u["wait"][j],
                    "shot",
                    u["shot"][j].tolist(),
                    "death",
                    u["death"][j].tolist(),
                    "win",
                    u["win"][j],
                )

    for key in ["current", "path", "competition", "unguarded", "role", "beats", "blend", "quarters", "still"]:
        p = bank["strict"][key]
        nominee = u["static_opponent" if key in ["current", "still"] else "opponent"]
        for mode in ["active", "other"]:
            prob = p[:, 2:4].sum(1) if mode == "other" else p[:, :4].sum(1)
            guess = np.where((p[:, 2:4].sum(1) > p[:, :2].sum(1)) | (mode == "other"), nominee, u["l"])
            vote = np.where(guess == u["l"], p[:, 0] > p[:, 1], p[:, 2] > p[:, 3])
            target = clean & alt if mode == "other" else clean
            candidates = (u["role"] < 4) & (alt if mode == "other" else True)
            cutoff = budget(u, prob)
            for value in [0.05, 0.1, 0.15, 0.2, 0.3, cutoff]:
                ix = alerts(u, 0, prob >= value, prob)
                if len(ix) < 5:
                    continue
                good = ix[target[ix]]
                seen = guess[good] == u["who"][good]
                direction = seen & (vote[good] == (u["role"][good] % 2 == 0))
                info = dict(
                    test=mode,
                    subset="budget100" if value == cutoff else "alert",
                    split="strict",
                    model=key,
                    n=len(ix),
                    threshold=value,
                    events=len(good),
                    rate=len(good) / len(ix),
                    expected=prob[ix].mean(),
                    early=(candidates[ix] & (lead[ix] < 64)).sum(),
                    too_fast=(lead[ix] < 64).sum(),
                    named=seen.sum(),
                    directed=direction.sum(),
                    dead=(u["death"][good, m[good]] <= 320).sum(),
                    wins=u["win"][good].sum(),
                )
                if len(good):
                    info.update(lead=np.median(lead[good]) / 64, damage=np.median(u["wait"][good]) / 64)
                rows.append(info)
                if key == "blend" and mode == "other" and value == 0.1:
                    show(ix, prob, bank["strict"]["current"][:, 2:4].sum(1), target)
    return pd.DataFrame(rows)


def main():
    u, x = load()
    y, tasks, binary = labels(u)
    forms = design(u, x)
    del x
    bank = fit(u, forms, y)
    table = pd.concat(
        [score(u, y, tasks, binary, bank), calls(u, bank), prices(u, y, binary, forms, bank)], ignore_index=True
    )
    table.to_csv(OUT / "monazitecue.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            table.test.eq("global") & table.split.eq("strict") & table.subset.eq("all"),
            ["model", "ref", "err", "prev", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
