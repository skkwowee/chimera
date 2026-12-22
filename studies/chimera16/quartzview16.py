"""Quartz. Who is exposed when a team gains one player?

Development-only Dahlia gun kills with exactly one lead at the kill
and through a decision 16 ticks later. Require a unique casualty at the
kill, no additional death before or at the decision, a continuing round,
the original killer and opponents still alive. No filter on future
survival, opportunity or engagement. Repeated pauses in rounds allowed.

Primary test: summed Brier for the next unique equalizing death within
320 ticks (5s), with one class per friendly slot plus none. Death by any
cause counts. An opponent dying first, a tie, a short round without an
event and no death all score none. Late requires >=64 ticks of warning
and retains early deaths as negatives. Recovery means another unique
opponent casualty is next in the 128 ticks after the equalizer, restoring
the one-player lead. No cause or intent is inferred. Loss is eventual
round defeat. No later event enters features.

Compare fresh anonymous reports (Sound) to Update, including friendly
telemetry, roster, estimated screens, movement, friendly shots and earlier
reports. Dahlia screen estimates gate opponent information by potential
sight. Assume shared friendly positions, actions, status and reports.
Reports are other player_sound steps within 1100 or gun weapon_fire
within 2000 units, split into 8-tick bins by noisy directional quadrant.
Suppress a channel in a bin if an ally emits it in range. These are replay
proxies, never actual perception, communications or continuous audio.
Coordinates are interpolated between available poses for these estimates.
No hidden enemy identity or position goes into the player features.
Printed slots are one-based, T 1..5 and CT 6..10. Zero means none.

Joint first fits clipped ridge regressions on living friendly rows.
Estimate total event mass by averaging team estimates. Distribute by
direct player scores with .005 added to each live player before
normalization. Direct simply caps total mass at one. Side is binary.
Role rotates recent cues among nonkillers, maintaining the killer and
falling back to self for a singleton. Swap cycles all teammates. Team
keeps pooled pulses. Stale substitutes personal cues from the 16 ticks
ending at the kill. Early and Late restrict new personal reports to
ticks 1..8 or 9..16. Reverse rotates quadrants 180 degrees. Frozen
uses only original kill information for the same eligible sample.
Opening means five still alive on the leading team. Mid means fewer.

Exploratory Choice holds Update's team mass fixed and fits conditional
softmax allocations with squared penalty 12 on training equalizers.
Predict at all clocks, holding all friendly candidates in contention.
Gear adds health, nearby teammates, readiness and activity. Motion adds
speed, turn and alignment, then Update adds current screen. Subset ally
folds original killer risk into none. Ranking is diagnostic among
actual equalizers only with fractional ties. Recovery models the next
opposing loss given each possible friendly casualty with ridge, weighted
by the Choice Update allocations. Flat uses the training restoration rate.
Wrong shifts support summaries and sounds. Standalone uses Side Update.
For recovery alerts, lead runs to the equalizing death, not recovery.

First alerts take first qualifying clock per round and highest score.
Rule requires a unique qualifying nonkiller. Unseen_pulse requires no
personal shot in the update, no potential screen contact now and a
potential auditory pulse. Paired requires such a player and one or more
similarly quiet teammates without a pulse. Compare to the one closest
in Choice Update risk. Close requires gap <=.03. New requires neither
player to have a personal cue in the earlier interval. Step excludes
guns. Each scope takes its own first eligible pair per round. Adjusted
subtracts the initial risk difference. Lead is median seconds on hits.
Revenge requires two gun kills with the second killing the attacker.
Only later description conditions on outcomes.

Strict excludes both teams, event and map, Teams allows shared maps,
Maps holds out maps alone. Pointwise intervals resample series with
fits fixed. Gains reduce Brier for forecast scores. For alerts they
are observed minus predicted rates, and for paired comparisons the
selected minus matched ally. Contrasts beyond primary are exploratory.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, load, norm, times
from exactbridge16 import partners
from history16 import OUT, development
from peonyview16 import landmark
from rotateroute16 import bootstrap
from scipy.optimize import minimize
from zephyrview16 import gaze


def cohort(d):
    before, raw = load()
    after, valid = landmark(before)
    rival = after["i"][:, None] // 5 != np.arange(10) // 5
    live = after["live"]
    equal = (live & ~rival).sum(1) == (live & rival).sum(1) + 1
    same = (live == before["live"][valid]).all(1)
    deaths = raw[raw[:, 5] == 1]
    r = after["r"]
    left, right = np.searchsorted(deaths[:, 0], [r, r + 1])
    unique = np.array(
        [
            ((deaths[l:h, 1] >= q - 16) & (deaths[l:h, 1] <= q)).sum() == 1
            for l, h, q in zip(left, right, after["tick"], strict=True)
        ]
    )
    ok = equal & same & unique
    now = {k: v[ok] for k, v in after.items()}
    old = {k: v[valid][ok] for k, v in before.items()}
    times(old, raw, d)
    times(now, raw, d)
    now["size"] = (live[ok] & ~rival[ok]).sum(1)
    now["side"] = ~rival[ok]
    now["friends"] = now["live"] & now["side"]
    assert (now["size"] >= 2).all()
    print("leads", len(now["r"]), np.bincount(now["size"]))
    return old, now, deaths


def labels(d, t, deaths):
    r, clock = t["r"], t["tick"]
    lo, hi = np.searchsorted(deaths[:, 0], [r, r + 1])
    victim = np.full(len(r), -1)
    lag = np.full(len(r), 999)
    restored = np.zeros(len(r), bool)
    tie = np.zeros(len(r), bool)
    response = np.full(len(r), 999)
    traded = np.zeros(len(r), bool)
    for k, (l, h) in enumerate(zip(lo, hi, strict=True)):
        later = deaths[l:h]
        later = later[later[:, 1] > clock[k]]
        if not len(later) or later[0, 1] - clock[k] > 320:
            continue
        first_tick = later[0, 1]
        if (later[:, 1] == first_tick).sum() != 1:
            tie[k] = True
            continue
        j = later[0, 3]
        if j < 0 or not t["side"][k, j]:
            continue
        assert t["live"][k, j]
        victim[k] = j
        lag[k] = first_tick - clock[k]
        if len(later) < 2:
            continue
        next_tick = later[1, 1]
        dst = later[1, 3]
        restored[k] = (
            dst >= 0
            and not t["side"][k, dst]
            and next_tick - first_tick <= 128
            and (later[:, 1] == next_tick).sum() == 1
        )
        if restored[k]:
            response[k] = next_tick - first_tick
            shooter = later[0, 2]
            ally = later[1, 2]
            traded[k] = (
                shooter == dst
                and ally >= 0
                and t["side"][k, ally]
                and ally != j
                and later[0, 4] == 1
                and later[1, 4] == 1
            )
    t.update(response=response, traded=traded)
    t["lag"] = lag
    t["victim"] = victim
    print("ties", tie.sum(), "equalizers", (victim >= 0).sum(), "restored", restored.sum())
    return dict(
        any=victim >= 0,
        late=(victim >= 0) & (lag >= 64),
        restored=restored,
        unrecovered=(victim >= 0) & ~restored,
        loss=d.win.to_numpy()[r] != (t["i"] < 5),
    )


def personal(t, a, i):
    x = t["x"][:, 1].astype(float)
    old = t["x"][:, 0].astype(float)
    n = len(a)
    k = x[a, i]
    prev = old[a, i]
    lead = t["i"][a]
    friends = t["friends"][a]
    others = friends & (np.arange(10) != i[:, None])
    foe = ~t["side"]
    screen = (t["geom"][:, 1, :, :, 3] > 0) & foe[:, None, :]
    shown = screen[a, i]
    seen = shown.any(1)
    also = screen[a] & others[:, :, None]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    speed = x[:, :, :3] - old[:, :, :3]
    arm = gaze(k)
    motion = norm(speed[a, i])
    line = t["geom"][a, 1, i, :, 1]
    gap = norm(x[a, :, :3] - k[:, None, :3])
    close = np.exp(-gap / 600)
    approach = norm(old[a, :, :3] - prev[:, None, :3]) - gap
    prior = t["own"][a, i]
    gun = t["own"][:, :, 1].any(2)
    damaged = x[:, :, 5] < old[:, :, 5]
    available = ready[a, i]
    shot = gun[a, i]
    wound = damaged[a, i]
    me = i == lead

    def top(z):
        return (z * others).max(1)

    def mean(z):
        return (z * others).sum(1) / (t["size"][a] - 1)

    cue = np.c_[seen, wound, shot, me, available]
    info = np.c_[
        np.ones(n),
        i < 5,
        me,
        t["size"][a] / 5,
        t["size"][a] == 5,
        t["seconds"][a] / 100,
        k[:, 13],
        k[:, 5] / 100,
        k[:, 5] < 35,
        wound,
        (prev[:, 5] - k[:, 5]) / 100,
        k[:, 6] / 100,
        k[:, 7] / 5000,
        k[:, 8].clip(0, 30) / 30,
        k[:, 8] <= 3,
        k[:, 9:13],
        k[:, 14] > 0,
        t["helmet"][a, 1, i],
        available,
        prior.reshape(n, -1),
        motion / 60,
        motion < 12,
        (arm * speed[a, i]).sum(1) / 60,
        (gaze(prev) * arm).sum(1),
        abs(k[:, 4]) / 45,
        shown.sum(1),
        seen,
        (shown & also.any(1)).any(1),
        (t["geom"][a, 1, i, :, 6] * shown).max(1),
        seen * shot,
        seen * available,
        seen * wound,
        me * wound,
        me * seen,
    ]
    team = np.c_[
        mean(x[a, :, 5]) / 100,
        mean(x[a, :, 7]) / 5000,
        mean(ready[a]),
        mean(gun[a]),
        mean(damaged[a]),
        mean(also.any(2)),
        top(close),
        mean(close),
        top(close * ready[a]),
        top(close * gun[a]),
        top(close * line),
        top(close * damaged[a]),
        top(close * also.any(2)),
        mean(line),
        top(approach) / 50,
        top(close * (approach > 10)),
        close[np.arange(n), lead],
        approach[np.arange(n), lead] / 50,
        x[a, lead, 5] / 100,
        screen[a, lead].any(1),
        gun[a, lead],
        damaged[a, lead],
    ]
    return np.c_[info, team], cue


def models(t, old, a, i):
    now, context = personal(t, a, i)
    past, earlier = personal(old, a, i)
    x = t["sounds"][a, i]
    prev = old["sounds"][a, i]
    same = a == np.roll(a, -1)
    peer = np.where(same, np.roll(i, -1), np.minimum.reduceat(i, np.flatnonzero(np.r_[True, a[1:] != a[:-1]]))[a])
    assert (peer != i).all()
    assert t["friends"][a, peer].all()
    winner = t["i"][a] == i
    # Within-role control changes nonkillers only.
    role = peer.copy()
    following = t["i"][a] == peer
    order = np.flatnonzero(t["friends"].reshape(-1))
    index = np.searchsorted(order, 10 * a + peer)
    role[following] = peer[index[following]]
    role[winner] = i[winner]
    assert ((role == t["i"][a]) == winner).all()

    def own(z, b):
        anybit = z.any(2)
        side = z[:, :, 1:].any(2)
        return np.c_[anybit, side, z[:, :, 0], anybit.any(1)[:, None] * b, side.any(1)[:, None] * b]

    def group(z):
        total = np.stack([z.any(-1), z[:, :, :, 1:].any(-1)], axis=-1)
        return ((total * t["friends"][:, :, None, None]).sum(1) / t["size"][:, None, None])[a].reshape(len(i), -1)

    def both(z):
        return np.column_stack([own(z[:, k], context) for k in range(2)])

    blocks = dict(
        base=past,
        update=now[:, 5:],
        previous=np.column_stack([own(prev[:, k], earlier) for k in range(2)]),
        oldstep=group(old["sounds"][:, :, 0]),
        oldgun=group(old["sounds"][:, :, 1]),
        teamstep=group(t["sounds"][:, :, 0]),
        teamgun=group(t["sounds"][:, :, 1]),
        step=own(x[:, 0], context),
        gun=own(x[:, 1], context),
        swap=both(t["sounds"][a, peer]),
        role=both(t["sounds"][a, role]),
        early=both(x[:, :, 1:]),
        late=both(x[:, :, :1]),
        stale=both(prev),
        reverse=both(np.roll(x, 2, axis=-1)),
        counts=x.any(-1).reshape(len(x), -1),
    )
    base = "base previous oldstep oldgun"
    direct = base + " update"
    pool = direct + " teamstep teamgun"
    variants = dict(
        frozen=base,
        update=direct,
        team=pool,
        sound=pool + " step gun",
        personal=direct + " step gun",
        steps=direct + " teamstep step",
        guns=direct + " teamgun gun",
    )
    for k in ("swap", "role", "early", "late", "stale", "reverse", "counts"):
        variants[k] = pool + " " + k
    offset = 0
    columns = {}
    for k, v in blocks.items():
        columns[k] = np.arange(offset, offset + v.shape[1])
        offset += v.shape[1]
    m = np.column_stack(list(blocks.values())).astype(float)
    forms = {name: np.concatenate([columns[key] for key in spec.split()]) for name, spec in variants.items()}
    assert np.isfinite(m).all()

    # Compact squared-penalty conditional choice model. Inputs here
    # describe only the prospective victims on the leading team.
    def cue(z):
        return np.c_[z.any((1, 2)), z[:, :, 1:].any((1, 2)), z[:, 0].any(1)]

    def state(t):
        start = t["x"][a, 0, i]
        player = t["x"][a, 1, i]
        killer = t["x"][a, 1, t["i"][a]]
        team = t["friends"][a] & (np.arange(10) != i[:, None])
        gap = norm(killer[:, :3] - player[:, :3])
        near = norm(t["x"][a, 1, :, :3] - player[:, None, :3])
        direct = np.exp(-near / 600)
        others = (direct * team).max(1)
        lined = (direct * team * t["geom"][a, 1, i, :, 1]).max(1)
        delta = player[:, :3] - start[:, :3]
        stand = (gaze(start) * gaze(player)).sum(1)
        shown = (t["geom"][a, 1, i, :, 3] > 0) & ~t["side"][a]
        injury = player[:, 5] < start[:, 5]
        fired = t["own"][a, i, 1].any(1)
        common = np.c_[
            winner,
            player[:, 5] / 100,
            injury,
            player[:, 6] / 100,
            player[:, 7] / 5000,
            player[:, 8].clip(0, 30) / 30,
            player[:, 9:12],
            player[:, 14] > 0,
            np.exp(-gap / 600),
            others,
            lined,
            fired,
            t["own"][a, i, 0].any(1),
        ]
        motion = np.c_[
            norm(delta) / 60,
            stand,
            (delta * gaze(player)).sum(1) / 60,
            ((killer[:, :3] - player[:, :3]) * gaze(player)).sum(1) / np.maximum(1, gap),
        ]
        visible = np.c_[shown.sum(1), (t["geom"][a, 1, i, :, 6] * shown).max(1), shown.any(1) & fired]
        return common, motion, visible

    history = np.c_[np.column_stack(state(old)), cue(prev[:, 0]), cue(prev[:, 1])]
    gear, motion, visible = state(t)
    ordinary = np.c_[history, gear, motion, visible]
    nowcue = np.c_[cue(x[:, 0]), cue(x[:, 1])]
    donor = t["sounds"][a, role]
    t["compact"] = dict(
        frozen=history,
        gear=np.c_[history, gear],
        motion=np.c_[history, gear, motion],
        update=ordinary,
        sound=np.c_[ordinary, nowcue],
        role=np.c_[ordinary, cue(donor[:, 0]), cue(donor[:, 1])],
        steps=np.c_[ordinary, cue(x[:, 0])],
        guns=np.c_[ordinary, cue(x[:, 1])],
    )
    return m, forms


def prepare():
    d = development()[0]
    old, t, deaths = cohort(d)
    t["prior"] = old["sounds"].any((2, 3, 4))
    a, i = np.where(t["friends"])
    y = labels(d, t, deaths)
    for key in ("size", "side", "friends"):
        old[key] = t[key]
    m, forms = models(t, old, a, i)
    z = {key: w[a] for key, w in y.items()}
    for key in ("any", "late", "unrecovered", "restored"):
        z["person_" + key] = z[key] & (t["victim"][a] == i)
    return d, t, a, i, y, m, forms, z


def allocations(t, a, i, scores, key):
    n = len(t["r"])
    alive = t["friends"]
    share = alive / t["size"][:, None]
    team = np.bincount(a, scores[key]) / t["size"]
    direct = np.zeros((n, 10))
    direct[a, i] = scores["person_" + key]
    smoothed = direct + 0.005 * alive
    assigned = smoothed / smoothed.sum(1, keepdims=True)
    variants = dict(
        joint=assigned * team[:, None],
        uniform=share * team[:, None],
        direct=direct / np.maximum(1, direct.sum(1, keepdims=True)),
    )
    return variants


def losses(pred, actual):
    null = 1 - pred.sum(1)
    assert null.min() > -1e-8
    return ((pred - actual) ** 2).sum(1) + (null - (~actual.any(1))) ** 2


def evaluate(d, t, a, i, y, p, split, rows):
    r = t["r"]
    forecasted = {}
    for key, z in y.items():
        grid = {}
        for name, scores in p.items():
            prob = np.bincount(a, scores[key]) / t["size"]
            grid["side", name] = prob
            if key != "loss":
                variants = allocations(t, a, i, scores, key)
                for label, q in variants.items():
                    grid[label, name] = q
        forecasted[key] = grid
        truth = (t["victim"][:, None] == np.arange(10)) & z[:, None]
        scopes = dict(all=r >= 0)
        if split == "strict" and key == "any":
            initial = first(r, t["tick"], np.zeros(len(r)), r >= 0)
            scopes.update(
                first=np.isin(np.arange(len(r)), initial),
                opening=t["size"] == 5,
                mid=t["size"] < 5,
                last=t["size"] == 2,
            )
        for scope, use in scopes.items():
            stats = bootstrap(d, r[use])
            types = ["side"]
            if key != "loss":
                types.append("joint")
                if scope == "all":
                    types.append("direct")
            for target in types:
                refs = ["update", "steps", "guns", "team", "swap", "role", "stale", "counts"]
                if split == "strict" and key == "any" and scope == "all":
                    refs += ["early", "late", "reverse", "personal"]
                if target == "direct" or split != "strict" or scope != "all":
                    refs = ["update", "role", "team"]
                tests = [(target, "sound", target, k) for k in refs]
                if target == "joint":
                    tests.extend([("joint", "sound", "uniform", "sound"), ("joint", "sound", "direct", "sound")])
                if split == "strict" and scope == "all":
                    tests += [
                        (target, "update", target, "frozen"),
                        (target, "steps", target, "update"),
                        (target, "guns", target, "update"),
                    ]
                for method, name, control, ref in tests:
                    q = grid[method, name][use]
                    b = grid[control, ref][use]
                    correct = z[use]
                    if target == "side":
                        loss = (q - correct) ** 2
                        base = (b - correct) ** 2
                        prob = q
                    else:
                        loss = losses(q, truth[use])
                        base = losses(b, truth[use])
                        prob = q.sum(1)
                    rows.append(
                        dict(
                            split=split,
                            test=target,
                            scope=scope,
                            label=key,
                            model=name,
                            ref=ref,
                            control=control,
                            n=use.sum(),
                            hits=correct.sum(),
                            rate=correct.mean(),
                            pred=prob.mean(),
                            brier=loss.mean(),
                            baseline=base.mean(),
                            **stats(base - loss),
                        )
                    )
    return forecasted


def ranking(d, t, y, forecasts, rows):
    r = t["r"]
    hero = t["i"]
    row = np.arange(len(r))
    for key in ("any", "late", "unrecovered"):
        q = forecasts[key]
        for focus in ("all", "allies"):
            eligible = t["friends"].copy()
            if focus == "allies":
                eligible[row, hero] = False
            named = (t["victim"][:, None] == np.arange(10)) & eligible & y[key][:, None]
            mask = named.any(1)
            stats = bootstrap(d, r[mask])
            scores = {}
            for label in ("sound", "update", "team", "stale", "swap", "role", "steps", "guns"):
                pred = q["joint", label]
                best = np.where(eligible, pred, -1).max(1)
                got = (pred == best[:, None]) & eligible
                scores[label] = ((named & got).sum(1) / got.sum(1))[mask]
            scores["chance"] = 1 / eligible.sum(1)[mask]
            if focus == "all":
                scores["killer"] = (t["victim"] == hero)[mask].astype(float)
            for name, s in scores.items():
                if name == "sound":
                    continue
                v = scores["sound"]
                rows.append(
                    dict(
                        split="strict",
                        test="ranking",
                        scope=focus,
                        label=key,
                        model="sound",
                        ref=name,
                        n=mask.sum(),
                        hits=v.sum(),
                        rate=v.mean(),
                        baseline=s.mean(),
                        **stats(v - s),
                    )
                )


def conditional(d, t, a, i, y, p, split, rows):
    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(group, return_index=True, return_inverse=True)
    if split == "maps":
        arena = d["map"].to_numpy()[r[idx]]
        folds = [(arena != z, arena == z) for z in np.unique(arena)]
    else:
        folds = list(partners(d, r[idx], 0, "both", split == "strict"))
    np.testing.assert_array_equal(sum(test.astype(int) for train, test in folds), np.ones(len(idx)))
    target = (t["victim"][a] == i).astype(float)
    mass = p["any"]["side", "update"]
    prob = {}
    for model, m in t["compact"].items():
        if split != "strict" and model not in ("frozen", "update", "sound", "role"):
            continue
        q = np.zeros(len(a))
        for train, test in folds:
            tr = (train[g] & y["any"])[a]
            te = test[g][a]
            xx = m[tr].astype(float)
            yy = target[tr]
            starts = np.flatnonzero(np.r_[True, np.diff(a[tr]) != 0])
            groups = np.cumsum(np.r_[True, np.diff(a[tr]) != 0]) - 1
            assert np.all(np.add.reduceat(yy, starts) == 1)

            def objective(w, u=xx, b=yy, h=starts, inv=groups):
                eta = u @ w
                raw = np.exp(eta)
                total = np.add.reduceat(raw, h)
                residual = raw / total[inv] - b
                return np.log(total).sum() - eta @ b + 6 * (w @ w), u.T @ residual + 12 * w

            sol = minimize(
                objective, np.zeros(m.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-7, "maxiter": 80}
            )
            assert sol.success
            q[te] = np.exp(m[te] @ sol.x)
        share = q / np.bincount(a, q)[a]
        pred = np.zeros_like(t["friends"], dtype=float)
        pred[a, i] = share * mass[a]
        prob[model] = pred
        np.testing.assert_allclose(pred.sum(1), mass)
    prob["linear"] = p["any"]["joint", "update"]
    prob["direct"] = p["any"]["direct", "update"]
    truth = t["victim"][:, None] == np.arange(10)
    tests = [("sound", "update"), ("sound", "role"), ("update", "frozen"), ("update", "linear"), ("sound", "direct")]
    if split == "strict":
        tests += [("motion", "gear"), ("update", "motion"), ("sound", "steps"), ("sound", "guns")]
    for scope, mask in dict(all=r >= 0, opening=t["size"] == 5, mid=t["size"] < 5).items():
        stats = bootstrap(d, r[mask])
        for name, ref in tests:
            lhs = losses(prob[name][mask], truth[mask])
            rhs = losses(prob[ref][mask], truth[mask])
            rows.append(
                dict(
                    split=split,
                    test="choice",
                    scope=scope,
                    label="any",
                    model=name,
                    ref=ref,
                    n=len(lhs),
                    hits=truth[mask].sum(),
                    brier=lhs.mean(),
                    baseline=rhs.mean(),
                    **stats(rhs - lhs),
                )
            )
    return prob


def recovery(d, t, a, i, y, forecasts, p, split, rows):
    """The same 5s hazard and role allocation for every recovery variant.
    Labels choose training rows only. Held forecasts enumerate all players."""
    r = t["r"]
    n = len(r)
    ids = np.arange(len(a))
    friends = t["friends"][a] & (np.arange(10) != i[:, None])
    x = t["x"][a, 1]
    me = x[ids, i]
    prev = t["x"][a, 0]
    old = prev[ids, i]

    def geometry(x, me):
        delta = me[:, None, :3] - x[:, :, :3]
        dist = norm(delta)
        aim = gaze(x.reshape(-1, x.shape[-1])).reshape(len(a), 10, 3)
        focus = (aim * delta).sum(2) / np.maximum(1, dist)
        return dist, focus

    gap, signed = geometry(x, me)
    start, last = geometry(prev, old)

    def pooled(z):
        return (z * friends).max(1)

    def team(z):
        return (z * friends).sum(1) / (t["size"][a] - 1)

    shot = t["own"][a, :, 1].any(2)
    hurt = prev[:, :, 5] > x[:, :, 5]
    sight = (t["geom"][a, 1, :, :, 3] > 0) & ~t["side"][a, None, :]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    share = (sight & sight[ids, None, i]).any(2)
    close = np.exp(-gap / 600)
    acoustic = t["sounds"][a].any((3, 4))
    base = np.c_[
        np.ones(len(a)),
        i == t["i"][a],
        t["seconds"][a] / 90,
        t["size"][a] / 5,
        i < 5,
        me[:, 13],
        me[:, 5] / 100,
        hurt[ids, i],
        shot[ids, i],
        sight[ids, i].any(1),
        team(x[:, :, 5]) / 100,
        team(x[:, :, 7]) / 5000,
        team(ready),
        team(shot),
        team(hurt),
        team(sight.any(2)),
    ]
    geometry_only = np.c_[
        pooled(close),
        team(close),
        pooled(close * ready),
        pooled(close * t["geom"][a, 1, i, :, 1]),
        pooled(close * (start - gap > 10)),
        pooled(close * np.maximum(0, signed)),
        pooled(close * np.maximum(0, signed - last)),
    ]
    support = np.c_[
        pooled(close * shot),
        pooled(close * hurt),
        pooled(close * sight.any(2)),
        pooled(close * share),
        pooled(close * ready * shot),
        pooled(close * ready * sight.any(2)),
    ]
    sounds = np.c_[acoustic[ids, i], pooled(close * acoustic[:, :, 0]), pooled(close * acoustic[:, :, 1])]
    boundaries = np.cumsum(t["size"])
    peer = np.where(ids + 1 < boundaries[a], ids + 1, boundaries[a] - t["size"][a])
    assert (a[peer] == a).all() and (peer != ids).all()
    broad = np.c_[base, geometry_only]
    models = dict(
        role=base,
        near=broad,
        support=np.c_[broad, support],
        sound=np.c_[broad, support, sounds],
        wrong=np.c_[broad, support[peer], sounds[peer]],
    )
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    if split == "maps":
        arena = d["map"].to_numpy()[r[ix]]
        folds = [(arena != v, arena == v) for v in np.unique(arena)]
    else:
        folds = list(partners(d, r[ix], 0, "both", split == "strict"))
    estimates = {k: np.zeros((n, 10)) for k in [*models, "flat"]}
    actual = t["victim"][a] == i
    for train, test in folds:
        tr = train[g][a] & actual
        te = test[g][a]
        out = y["restored"][a[tr]].astype(float)
        estimates["flat"][a[te], i[te]] = out.mean()
        for name, m in models.items():
            design = m[tr]
            penalty = np.eye(m.shape[1]) * 25
            penalty[0, 0] = 0
            w = np.linalg.solve(design.T @ design + penalty, design.T @ out)
            estimates[name][a[te], i[te]] = (m[te] @ w).clip(0, 1)
    all_stats = bootstrap(d, r)
    for label in ("restored", "unrecovered"):
        target = y[label]
        base_pred = {k: (p["update"] * (v if label == "restored" else 1 - v)).sum(1) for k, v in estimates.items()}
        base_pred["standalone"] = forecasts[label]["side", "update"]
        for name, ref in [
            ("sound", "standalone"),
            ("flat", "standalone"),
            ("near", "role"),
            ("support", "near"),
            ("sound", "support"),
            ("sound", "wrong"),
            ("sound", "flat"),
        ]:
            q = base_pred[name]
            b = base_pred[ref]
            loss = (q - target) ** 2
            baseline = (b - target) ** 2
            rows.append(
                dict(
                    split=split,
                    test="recovery",
                    scope="all",
                    label=label,
                    model=name,
                    ref=ref,
                    n=n,
                    hits=target.sum(),
                    rate=target.mean(),
                    pred=q.mean(),
                    brier=loss.mean(),
                    baseline=baseline.mean(),
                    **all_stats(baseline - loss),
                )
            )
        if split != "strict":
            continue
        for name in ("sound", "flat"):
            for cut in [0.12, 0.18] if label == "restored" else [0.3, 0.45]:
                q = base_pred[name]
                use = first(r, t["tick"], q, q >= cut)
                if not len(use):
                    continue
                h = use[target[use]]
                rows.append(
                    dict(
                        split=split,
                        test="first_return",
                        scope="all",
                        label=label,
                        model=name,
                        threshold=cut,
                        n=len(use),
                        hits=len(h),
                        false=len(use) - len(h),
                        pred=q[use].mean(),
                        rate=len(h) / len(use),
                        lead=np.median(t["lag"][h]) / 64 if len(h) else None,
                        lead1=(t["lag"][h] >= 64).sum(),
                        won=(~y["loss"][h]).sum(),
                        **bootstrap(d, r[use])(target[use] - q[use]),
                    )
                )


def calls(d, t, y, forecasts, rows):
    r = t["r"]
    role = t["i"]
    row = np.arange(len(r))
    for name in ("sound", "update"):
        for key, threshold in [("any", 0.2), ("any", 0.35), ("late", 0.15), ("unrecovered", 0.18), ("restored", 0.08)]:
            for scope in ("all", "ally", "side"):
                q = forecasts[key]["joint", name].copy()
                if scope == "ally":
                    q[row, role] = -1
                picked = q.argmax(1)
                prob = q[row, picked]
                cut = threshold
                if scope == "side":
                    prob = forecasts[key]["side", name]
                    cut = threshold + 0.15
                correct = y[key] & ((picked == t["victim"]) | (scope == "side"))
                ids = first(r, t["tick"], prob, prob >= cut)
                if len(ids) == 0:
                    continue
                hit = ids[correct[ids]]
                lag = t["lag"][hit]
                residual = correct[ids] - prob[ids]
                rows.append(
                    dict(
                        test="first",
                        split="strict",
                        scope=scope,
                        label=key,
                        model=name,
                        n=len(ids),
                        rounds=len(np.unique(r)),
                        hits=len(hit),
                        false=len(ids) - len(hit),
                        threshold=cut,
                        pred=prob[ids].mean(),
                        rate=correct[ids].mean(),
                        lead=np.median(lag) / 64 if len(hit) else None,
                        lead1=(lag >= 64).sum(),
                        restored=y["restored"][hit].sum(),
                        won=(~y["loss"][hit]).sum(),
                        other=y[key][ids].sum() - len(hit),
                        killer=(role[hit] == t["victim"][hit]).sum(),
                        **bootstrap(d, r[ids])(residual),
                    )
                )
                if name == "sound" and key == "any" and threshold == 0.2 and scope in ("all", "ally"):
                    base = forecasts[key]["joint", "update"][row, picked]
                    bit = t["sounds"][row, picked].any((2, 3))
                    change = (prob - base > 0.04) & bit.any(1)
                    for j in np.r_[hit[(lag >= 64) & change[hit]][:2], ids[~correct[ids] & change[ids]][:1]]:
                        print(
                            "case",
                            scope,
                            int(r[j]),
                            d.iloc[r[j]]["map"],
                            "tick",
                            t["tick"][j],
                            "killer",
                            role[j] + 1,
                            "pick",
                            picked[j] + 1,
                            "step,gun",
                            bit[j],
                            "p0,p",
                            round(base[j], 3),
                            round(prob[j], 3),
                            "lost slot",
                            t["victim"][j] + 1,
                            "lag",
                            t["lag"][j],
                            "restored",
                            y["restored"][j],
                            "win",
                            ~y["loss"][j],
                        )
    for label, mask in dict(no_equalizer=~y["any"], restored=y["restored"], unrecovered=y["unrecovered"]).items():
        win = ~y["loss"]
        rows.append(
            dict(
                test="outcome",
                split="strict",
                scope="all",
                label=label,
                n=mask.sum(),
                hits=win[mask].sum(),
                rate=win[mask].mean(),
                pred=1 - forecasts["loss"]["side", "sound"][mask].mean(),
            )
        )


def extra(d, t, y, choice, forecasts, rows):
    r = t["r"]
    a = np.arange(len(r))
    hero = t["i"]
    actual = t["victim"]
    victim = t["friends"] & (actual[:, None] == np.arange(10))
    win = ~y["loss"]
    for scope, group in dict(all=r >= 0, killer=hero == actual, ally=hero != actual, late=y["late"]).items():
        for tag, mask in dict(revenge=t["traded"], other=y["restored"] & ~t["traded"], lost=y["unrecovered"]).items():
            use = group & mask
            if not use.any():
                continue
            expected = 1 - forecasts["loss"]["side", "update"][use]
            rows.append(
                dict(
                    test="descriptive",
                    scope=scope,
                    label=tag,
                    n=use.sum(),
                    rate=win[use].mean(),
                    hits=win[use].sum(),
                    pred=expected.mean(),
                    lead=np.median(t["lag"][use]) / 64,
                    reply=np.median(t["response"][use]) / 64 if tag != "lost" else None,
                    **bootstrap(d, r[use])(win[use] - expected),
                )
            )
    for scope in ("all", "ally"):
        eligible = t["friends"].copy()
        if scope == "ally":
            eligible[a, hero] = False
        for model in ("sound", "update", "steps"):
            pred = choice[model]
            recipient = np.where(eligible, pred, -1).argmax(1)
            prob = pred[a, recipient]
            for cut in (0.10, 0.20, 0.30):
                idx = first(r, t["tick"], prob, prob >= cut)
                if not len(idx):
                    continue
                truth = recipient[idx] == actual[idx]
                h = idx[truth]
                rows.append(
                    dict(
                        test="choice_first",
                        scope=scope,
                        split="strict",
                        model=model,
                        label="any",
                        threshold=cut,
                        rounds=len(np.unique(r)),
                        n=len(idx),
                        false=len(idx) - len(h),
                        hits=len(h),
                        pred=prob[idx].mean(),
                        rate=truth.mean(),
                        killer=(actual[h] == hero[h]).sum(),
                        lead1=y["late"][h].sum(),
                        lead=np.median(t["lag"][h]) / 64 if len(h) else None,
                        won=win[h].sum(),
                        restored=y["restored"][h].sum(),
                        **bootstrap(d, r[idx])(truth - prob[idx]),
                    )
                )
                if scope == "ally" and cut == 0.1 and model == "sound":
                    signals = t["sounds"][a, recipient].any((2, 3))
                    for j in np.r_[h[y["late"][h] & signals[h].any(1)][:2], h[y["restored"][h]][:2], idx[~truth][:1]]:
                        print(
                            "choice ally",
                            int(r[j]),
                            d.iloc[r[j]]["map"],
                            "round",
                            int(d.iloc[r[j]]["round"]),
                            "tick",
                            t["tick"][j],
                            "killer",
                            hero[j] + 1,
                            "name",
                            recipient[j] + 1,
                            "q",
                            round(prob[j], 3),
                            "step,gun",
                            signals[j],
                            "first",
                            actual[j] + 1,
                            "lag",
                            t["lag"][j],
                            "restore lag",
                            t["response"][j],
                            "trade",
                            t["traded"][j],
                            "win",
                            win[j],
                        )
        for label, mask in dict(all=r >= 0, mid=t["size"] < 5, opening=t["size"] == 5).items():
            stats = bootstrap(d, r[mask])
            truth = victim[mask] & eligible[mask]
            for method, control in [
                ("sound", "update"),
                ("steps", "update"),
                ("sound", "role"),
                ("update", "frozen"),
                ("update", "motion"),
            ]:
                loss = losses(choice[method][mask] * eligible[mask], truth)
                baseline = losses(choice[control][mask] * eligible[mask], truth)
                rows.append(
                    dict(
                        test="subset",
                        scope=scope,
                        split="strict",
                        model=method,
                        ref=control,
                        label=label,
                        n=len(loss),
                        hits=truth.sum(),
                        brier=loss.mean(),
                        baseline=baseline.mean(),
                        **stats(baseline - loss),
                    )
                )


def screen_rules(d, t, y, choice, rows):
    """Fixed role-eligible rules, first per round. Selection uses no score."""
    r = t["r"]
    show = ((t["geom"][:, :, :, :, 3] > 0) & ~t["side"][:, None, None, :]).any(3)
    old, current = show[:, 0], show[:, 1]
    fired = t["own"][:, :, 1].any(2)
    pulse = t["sounds"].any((2, 3, 4))
    injured = t["x"][:, 1, :, 5] < t["x"][:, 0, :, 5]
    allowed = t["friends"] & (np.arange(10) != t["i"][:, None])
    masks = dict(
        new=current & ~old,
        held=current & old,
        gone=old & ~current,
        seen=current,
        prior=old,
        firing=fired,
        contact=current | fired,
        quiet_new=current & ~old & ~fired & ~injured,
        unseen_pulse=~current & pulse & ~fired,
        marked=current & pulse,
        only_sight=current & ~pulse,
    )
    for name, mask in masks.items():
        keep = mask & allowed
        # Avoid naming one among tied qualifying teammates.
        pick = keep.argmax(1)
        idx = first(r, t["tick"], np.zeros(len(r)), keep.sum(1) == 1)
        if not len(idx):
            continue
        correct = t["victim"][idx] == pick[idx]
        h = idx[correct]
        for model in ("frozen", "motion", "update", "sound"):
            q = choice[model][idx, pick[idx]]
            rows.append(
                dict(
                    test="rule",
                    scope="ally",
                    split="strict",
                    model=model,
                    label=name,
                    rounds=len(np.unique(r)),
                    hits=len(h),
                    n=len(idx),
                    false=len(idx) - len(h),
                    pred=q.mean(),
                    rate=correct.mean(),
                    lead1=y["late"][h].sum(),
                    lead=np.median(t["lag"][h]) / 64 if len(h) else None,
                    restored=y["restored"][h].sum(),
                    won=(~y["loss"][h]).sum(),
                    **bootstrap(d, r[idx])(correct - q),
                )
            )
        if name == "new":
            for j in np.r_[h[y["late"][h]][:2], h[y["restored"][h]][:1], idx[~correct][:1]]:
                print(
                    "new screen",
                    int(r[j]),
                    d.iloc[r[j]]["map"],
                    "round",
                    int(d.iloc[r[j]]["round"]),
                    "tick",
                    t["tick"][j],
                    "killer",
                    t["i"][j] + 1,
                    "name",
                    pick[j] + 1,
                    "fire",
                    fired[j, pick[j]],
                    "step,gun",
                    t["sounds"][j, pick[j]].any((1, 2)),
                    "p-motion,p-update",
                    round(choice["motion"][j, pick[j]], 3),
                    round(choice["update"][j, pick[j]], 3),
                    "actual",
                    t["victim"][j] + 1,
                    "lag",
                    t["lag"][j],
                    "recovery",
                    t["response"][j],
                    "win",
                    ~y["loss"][j],
                )


def matched(d, t, y, choice, forecasts, rows):
    """Pair unique newly signalled quiet ally with a quiet teammate
    who has no report. At most one pair per round in each comparison."""
    a = np.arange(len(t["r"]))
    r = t["r"]
    visible = ((t["geom"][:, 1, :, :, 3] > 0) & ~t["side"][:, None, :]).any(2)
    quiet = t["friends"] & ~visible & ~t["own"][:, :, 1].any(2)
    quiet[a, t["i"]] = False
    recent = t["sounds"].any((3, 4))
    flag = recent.any(2)
    exposed = flag & quiet
    other = quiet & ~flag
    eligible = (exposed.sum(1) == 1) & other.any(1)
    chosen = exposed.argmax(1)
    base = choice["update"]
    gap = np.abs(base - base[a, chosen, None])
    comparison = np.where(other, gap, np.inf).argmin(1)
    for key, mask in dict(
        all=eligible,
        close=eligible & (gap[a, comparison] <= 0.03),
        step=eligible & recent[a, chosen, 0] & ~recent[a, chosen, 1],
        gun=eligible & recent[a, chosen, 1],
        new=eligible & ~t["prior"][a, chosen] & ~t["prior"][a, comparison],
    ).items():
        use = first(r, t["tick"], np.zeros(len(r)), mask)
        for label in ("any", "late"):
            hit = (t["victim"][use] == chosen[use]) & y[label][use]
            wrong = (t["victim"][use] == comparison[use]) & y[label][use]
            reference = base if label == "any" else forecasts["late"]["joint", "update"]
            offset = reference[use, chosen[use]] - reference[use, comparison[use]]
            raw = hit.astype(float) - wrong
            for method, delta in [("paired", raw), ("adjusted", raw - offset)]:
                rows.append(
                    dict(
                        test=method,
                        split="strict",
                        scope=key,
                        label=label,
                        n=len(use),
                        hits=hit.sum(),
                        rate=hit.mean(),
                        other=wrong.sum(),
                        baseline=wrong.mean(),
                        pred=offset.mean(),
                        **bootstrap(d, r[use])(delta),
                    )
                )
            if label == "late" and key == "close":
                for j in np.r_[use[hit][:2], use[wrong][:1]]:
                    print(
                        "paired",
                        r[j],
                        d.iloc[r[j]]["map"],
                        int(d.iloc[r[j]]["round"]),
                        "tick",
                        t["tick"][j],
                        "killer",
                        t["i"][j] + 1,
                        "pick",
                        chosen[j] + 1,
                        "control",
                        comparison[j] + 1,
                        "actual",
                        t["victim"][j] + 1,
                        "step,gun",
                        recent[j, chosen[j]],
                        "lag",
                        t["lag"][j],
                        "restored",
                        y["restored"][j],
                        "won",
                        ~y["loss"][j],
                    )


def main():
    d, t, a, i, y, m, forms, z = prepare()
    rows = []
    for split, p in forecast(d, dict(r=t["r"][a]), m, forms, z):
        forecasts = evaluate(d, t, a, i, y, p, split, rows)
        choice = conditional(d, t, a, i, y, forecasts, split, rows)
        recovery(d, t, a, i, y, forecasts, choice, split, rows)
        if split == "strict":
            matched(d, t, y, choice, forecasts, rows)
            screen_rules(d, t, y, choice, rows)
            extra(d, t, y, choice, forecasts, rows)
            ranking(d, t, y, forecasts, rows)
            calls(d, t, y, forecasts, rows)
    pd.DataFrame(rows).to_csv(OUT / "quartzview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
