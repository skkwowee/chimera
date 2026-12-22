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
The appended cover_* study is strictly spectator-only. It uses both
sides' lines of sight and locations. None enter the player models.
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
    t["cover_history"] = old["geom"][:, 0]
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


def cover_graph(t):
    """Spectator-only graph of threats to all living teammates.

    A potential incoming line from opponent E to A is covered when
    another teammate B also has a possible screen of E. E's sight
    depends on their aim, static geometry, smoke and flash estimates.
    We do not equate that with firing, perception or communication.
    The primary comparison uses the most centered uncovered incoming
    line at the kill, adding .001 times proximity then using slot order. Follow that exact
    pair through the +16 decision, irrespective of later outcomes.
    """
    slots = np.arange(10)
    n = len(t["r"])
    u = np.arange(n)
    friends = t["friends"]
    enemies = t["live"] & ~t["side"]
    valid = friends[:, :, None] & enemies[:, None, :]
    previous = t["cover_history"]
    # Mappings are defined within the surviving enemy roster. Keep
    # singleton rosters unchanged rather than creating dead sightings.
    shift = np.empty((n, 10), int)
    for k in range(n):
        live = np.flatnonzero(enemies[k])
        shift[k] = slots
        shift[k, live] = np.roll(live, 1)

    def bank(data):
        view = (data[:, :, :, 3] > 0) & valid
        threat = (data[:, :, :, 3].transpose(0, 2, 1) > 0) & valid
        strength = data[:, :, :, 4].transpose(0, 2, 1)
        near = data[:, :, :, 0]
        support = (view.sum(1, keepdims=True) - view) > 0
        unguarded = threat & ~support
        prior = np.where(unguarded, strength + 0.001 * near, -1)
        a, e = np.divmod(prior.reshape(n, -1).argmax(1), 10)
        # Placeholders for rows without an initial subject are masked.
        return dict(
            view=view,
            threat=threat,
            near=near,
            support=support,
            open=unguarded,
            strength=strength,
            a=a,
            e=e,
            aim=data[:, :, :, 4],
            wall=data[:, :, :, 1].transpose(0, 2, 1) > 0,
            smoke=data[:, :, :, 2].transpose(0, 2, 1) > 0,
        )

    pre = bank(previous)
    old = bank(t["geom"][:, 0])
    new = bank(t["geom"][:, 1])
    chosen = old["open"].any((1, 2))
    a, e = old["a"], old["e"]
    key = (u, a, e)

    def margins(b):
        v = b["view"]
        q = b["threat"]

        def pool(m):
            return np.c_[m.sum((1, 2)), m.any(2).sum(1), m.any(1).sum(1), (m.sum(1) > 1).sum(1), (m.sum(2) > 1).sum(1)]

        return np.c_[
            pool(v),
            pool(q),
            (v & q).sum((1, 2)),
            (b["aim"] * v).max((1, 2)),
            (b["strength"] * q).max((1, 2)),
            (b["near"] * q).max((1, 2)),
            (b["near"] * v).max((1, 2)),
        ]

    def count(mask):
        return mask.sum((1, 2))

    def joint(b):
        original = old["open"]
        lost = original & ~b["threat"]
        helped = original & b["support"] & b["threat"]
        unresolved = original & b["open"]
        others = ~original & b["open"]
        return np.c_[
            count(lost),
            count(helped),
            count(unresolved),
            count(others),
            lost[key],
            helped[key],
            unresolved[key],
            lost[u, t["i"]].sum(1),
            unresolved[u, t["i"]].sum(1),
            count(lost & ~b["wall"]),
            count(lost & b["smoke"]),
        ]

    wrong = {}
    for k, v in new.items():
        if v.ndim == 3:
            wrong[k] = np.take_along_axis(v, shift[:, None, :], axis=2)
    teammates = friends & (slots != a[:, None])
    potential = teammates & new["view"][u, :, e]
    visible = teammates & old["view"][u, :, e]
    assert not visible[chosen].any()
    assert (potential.any(1) == new["support"][key]).all()
    t["focus"] = dict(
        a=a,
        e=e,
        valid=chosen,
        covered=potential.any(1),
        lost=~new["threat"][key],
        wall=~new["wall"][key],
        previous=pre["open"][key],
        others=potential,
        changeable=enemies.sum(1) > 1,
        danger=old["strength"][key],
        range=old["near"][key],
        off=old["view"][key],
        rank=old["open"].sum((1, 2)),
        new=~old["open"] & new["open"],
    )
    return margins(pre), margins(old), margins(new), joint(pre), joint(new), joint(wrong)


def cover_facts(d, t, y):
    """Freeze role assignment, then link damage, kills and recovery.

    Survival includes earlier round ends without any death of A.
    Lead means no unique next equalizing death in the five seconds
    following the checkpoint. Revenge requires the strict gun trade
    defined in labels. Neither depends on what caused the screen to
    close. The cover_cases table reuses killer for number of first
    helpers who both acquired this screen and hit that enemy within
    two seconds, breaking simultaneous ties in demo event order.
    """
    p = t["focus"]
    a, e = p["a"], p["e"]
    n = len(a)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    hit, back, ally, killed, help_kill, answer, harm = np.full((7, n), 999)
    owner = np.full(n, -1)
    for k, r in enumerate(t["r"]):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, val = raw[lo:hi].T
        dt = tick - t["tick"][k]
        past = (dt > -16) & (dt <= 0)
        hostile = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hp = hostile & (kind == 0) & (gun == 1) & (val > 0)
        death = kind == 1
        other = (i // 5 == a[k] // 5) & (i != a[k])
        cost = (j // 5 == a[k] // 5) & (j != a[k])

        def first_lag(m, dt=dt):
            return dt[m & (dt > 0)].min(initial=999)

        hit[k] = first_lag(hp & (i == e[k]) & (j == a[k]))
        back[k] = first_lag(hp & (j == e[k]) & (i == a[k]))
        helper = hp & (j == e[k]) & other
        ally[k] = first_lag(helper)
        if ally[k] < 999:
            owner[k] = i[helper & (dt == ally[k])][0]
        killed[k] = first_lag(death & (j == a[k]))
        help_kill[k] = first_lag(death & (gun == 1) & (j == e[k]) & other & (i >= 0))
        answer[k] = first_lag(hp & (i == e[k]) & cost)
        harm[k] = (hp & (i == e[k]) & (j == a[k]) & past).any()
    p.update(
        hit=hit,
        help=ally,
        killed=killed,
        owner=owner,
        prior_harm=harm.astype(bool),
        help_kill=help_kill,
        other_hit=answer,
    )
    outcome = dict(
        win=~y["loss"],
        lead=~y["any"],
        restore=y["restored"],
        revenge=t["traded"],
        survive=killed > 128,
        hit=hit <= 128,
        other_hit=answer <= 128,
        reply=ally <= 128,
        covered_hit=(ally <= 128) & (ally < hit),
        counter=back <= 128,
        save=(ally <= 128) & (killed > 128),
        team_kill=help_kill <= 128,
    )
    print(
        "cover",
        n,
        "open",
        p["valid"].sum(),
        "lost",
        (p["valid"] & p["lost"]).sum(),
        "new support",
        (p["valid"] & p["covered"]).sum(),
        flush=True,
    )
    return outcome


def cover_adjust(d, t, targets, rows):
    """First exposed lead per round. Contrast the change in opportunity.

    Clear means the selected enemy's screen of the vulnerable player
    closes, whether or not another friend acquires that enemy. Support
    means a new friend can see that enemy. These effects can coincide.
    The comparison is associational and the checkpoint conditions on
    no death during 250 ms. Adjusted linear probability differences
    include size, economy, HP, timing and pre-kill exposure. Updated
    controls add movement and damage through the checkpoint, which can
    themselves mediate a change. Resample series and refit contrasts.
    """
    r = t["r"]
    p = t["focus"]
    n = len(r)
    u = np.arange(n)
    a, e = p["a"], p["e"]
    old, x = t["x"][:, 0], t["x"][:, 1]
    ours = t["friends"]
    theirs = t["live"] & ~ours
    speed = norm(x[:, :, :3] - old[:, :, :3]) / 60

    def totals(q):
        return np.c_[((q * ours).sum(1)), ((q * theirs).sum(1))]

    clock = t["seconds"]
    size = t["size"]
    bomb = x[u, t["i"], 13]
    start = np.c_[
        np.ones(n),
        t["i"] < 5,
        clock / 100,
        bomb,
        size == 2,
        size == 3,
        size == 4,
        totals(old[:, :, 5]) / 100,
        totals(old[:, :, 7]) / 10000,
        old[u, a, 5] / 100,
        old[u, e, 5] / 100,
        old[u, a, 7] / 4500,
        old[u, e, 7] / 4500,
        a == t["i"],
        p["off"],
        p["rank"],
        p["range"],
        p["danger"],
        p["previous"],
    ]
    motion = np.c_[
        totals(old[:, :, 5] - x[:, :, 5]) / 100,
        totals(speed),
        speed[u, a],
        speed[u, e],
        x[u, a, 5] / 100,
        x[u, e, 5] / 100,
        p["prior_harm"],
        t["own"][u, a, 1].sum(1),
        t["own"][u, e, 1].sum(1),
    ]
    expanded = np.c_[start, motion]
    first_ids = first(r, t["tick"], np.zeros(n), p["valid"])
    first_mask = np.isin(u, first_ids)
    p["first"] = first_mask
    for name, mask in dict(
        all=first_mask,
        early=first_mask & (size == 5),
        no_hit=first_mask & ~p["prior_harm"],
        persistent=first_mask & p["previous"],
        all_clocks=p["valid"],
        self_wall=first_mask & (~p["lost"] | p["self_break"]),
        enemy_wall=first_mask & (~p["lost"] | p["enemy_break"]),
        self_vs_enemy=first_mask & (p["self_break"] | p["enemy_break"]),
    ).items():
        if mask.sum() < 60:
            continue
        group = pd.factorize(d.series.iloc[r[mask]])[0]
        m = group.max() + 1
        wt = np.vstack([np.ones(m), np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=1000)])
        outcomes = np.column_stack(list(targets.values()))[mask].astype(float)
        # Separate change of support from closure of enemy view.
        for tag, cov in [("raw", start[:, :1]), ("initial", start), ("updated", expanded)]:
            if name != "all" and tag != "updated":
                continue
            contrasts = (
                ("self_break",)
                if name == "self_vs_enemy"
                else ("lost",)
                if name.endswith("_wall")
                else ("lost", "covered")
            )
            for measure in contrasts:
                treatment = p[measure][mask]
                if min(treatment.sum(), (~treatment).sum()) < 12:
                    continue
                other = p["lost" if measure == "covered" else "covered"]
                design = np.c_[p[measure], cov] if tag == "raw" else np.c_[p[measure], cov, other]
                design = design[mask]
                xx = np.stack([design[group == h].T @ design[group == h] for h in range(m)])
                xy = np.stack([design[group == h].T @ outcomes[group == h] for h in range(m)])
                reg = np.diag(np.r_[0.0, 0.0, np.ones(design.shape[1] - 2)])
                inv = np.linalg.pinv(np.tensordot(wt, xx, axes=1) + reg, hermitian=True)
                coef = np.einsum("ik,ikj->ij", inv[:, 0], np.tensordot(wt, xy, axes=1))
                lo, hi = np.quantile(coef[1:], [0.025, 0.975], axis=0)
                for j, key in enumerate(targets):
                    if name != "all" and key not in ("win", "survive", "reply", "hit"):
                        continue
                    value = outcomes[:, j]
                    rows.append(
                        dict(
                            split="development",
                            test="cover_adjust",
                            scope=name,
                            label=key,
                            model=measure,
                            ref=tag,
                            control="first" if name != "all_clocks" else "all",
                            n=mask.sum(),
                            hits=treatment.sum(),
                            rate=value[treatment].mean(),
                            baseline=value[~treatment].mean(),
                            gain=coef[0, j],
                            low=lo[j],
                            high=hi[j],
                            series=m,
                        )
                    )
    return start, motion


def cover_refit(d, t, targets, forms, graph, rows):
    """Compare held models on all clocks with a real initial threat.
    Base includes the earlier graph and updated health, firing and
    movement. Counts adds current marginal opportunities, while Link
    tracks prior and current assignment changes. Wrong rotates current
    enemy identity among survivors. Lag substitutes the pre-kill graph.
    """
    from varisciteview16 import ridge

    p = t["focus"]
    past, initial, latest, lag, links, wrong = graph
    mask = p["valid"]
    r = t["r"]
    n = len(r)
    base = np.c_[forms[0], forms[1], past, initial]
    count = np.c_[base, latest]
    x = dict(base=base, counts=count, link=np.c_[count, links], wrong=np.c_[count, wrong], lag=np.c_[count, lag])

    # Stronger control than pooled counts: direct geometry of A / E
    # and maximal aim or proximity of another friend to that exact E.
    # Direct observes this both at the kill and at the forecast.
    def direct_geometry(at):
        u = np.arange(n)
        a, e = p["a"], p["e"]
        ally = t["friends"] & (np.arange(10) != a[:, None])
        g = t["geom"][:, at]
        lead = g[u, a, e, :6]
        danger = g[u, e, a, :6]
        third = g[u, :, e, :6] * ally[:, :, None]
        reverse = g[u, e, :, :6] * ally[:, :, None]
        return np.c_[lead, danger, third.max(1), reverse.max(1)]

    direct = np.c_[count, direct_geometry(0), direct_geometry(1)]
    x.update(direct=direct, marked=np.c_[direct, links], placebo=np.c_[direct, wrong])
    labels = np.column_stack(list(targets.values())).astype(float)
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(groups, return_index=True, return_inverse=True)
    folds = {split: list(partners(d, r[ix], 0, "both", split == "strict")) for split in ("strict", "teams")}
    pred = {k: ridge(v, labels, mask, g, folds, 20, True) for k, v in x.items()}
    for split in folds:
        for scope, sel in dict(eligible=mask, first=p["first"], changeable=mask & p["changeable"]).items():
            if sel.sum() < 20:
                continue
            ci = bootstrap(d, r[sel])
            for model, ref in [
                ("counts", "base"),
                ("link", "counts"),
                ("link", "wrong"),
                ("link", "lag"),
                ("direct", "counts"),
                ("marked", "direct"),
                ("marked", "placebo"),
            ]:
                if model in ("direct", "marked") and scope != "eligible":
                    continue
                loss = (pred[model][split].clip(0, 1) - labels) ** 2
                prior = (pred[ref][split].clip(0, 1) - labels) ** 2
                for j, label in enumerate(targets):
                    if label not in ("win", "lead", "survive", "hit", "reply", "save", "other_hit"):
                        continue
                    if (scope != "eligible" or model in ("direct", "marked")) and label not in (
                        "win",
                        "survive",
                        "reply",
                    ):
                        continue
                    rows.append(
                        dict(
                            split=split,
                            test="cover_refit",
                            scope=scope,
                            label=label,
                            model=model,
                            ref=ref,
                            n=sel.sum(),
                            hits=labels[sel, j].sum(),
                            brier=loss[sel, j].mean(),
                            baseline=prior[sel, j].mean(),
                            **ci((prior[:, j] - loss[:, j])[sel]),
                        )
                    )
    print("fit", n, flush=True)
    return dict(zip(targets, pred["link"]["teams"].clip(0, 1).T, strict=True))


def cover_examples(d, t, targets, pred, rows):
    """Disentangle an intervening wall from other lost views. One row
    per eligible round for coverage counts. Alert uses the first score
    at or over the threshold per round. "Reply" requires any other ally to
    damage this rival with a gun, with no requirement for incoming harm.
    """
    p = t["focus"]
    r = t["r"]
    u = np.arange(len(r))
    support = p["covered"]
    hit = targets["reply"]
    same = hit & p["others"][u, p["owner"]]
    loss = p["lost"]
    assert not (same & ~support).any()
    cuts = dict(
        stays=~loss,
        self_break=p["self_break"],
        enemy_break=p["enemy_break"],
        both_break=p["both_break"],
        obstruction=loss & p["wall"],
        other_closure=loss & ~p["wall"],
        supported=support,
        solo=~support,
        recovery=targets["revenge"],
    )
    for key, mask in cuts.items():
        ids = np.flatnonzero(p["first"] & mask)
        if not len(ids):
            continue
        rows.append(
            dict(
                split="development",
                test="cover_cases",
                scope=key,
                label="survive",
                n=len(ids),
                hits=targets["survive"][ids].sum(),
                won=targets["win"][ids].sum(),
                restored=targets["revenge"][ids].sum(),
                reply=hit[ids].sum(),
                killer=same[ids].sum(),
                other=targets["other_hit"][ids].sum(),
                rate=targets["survive"][ids].mean(),
            )
        )
    for name, dt in dict(reply=p["help"], hit=p["hit"]).items():
        score = pred[name]
        for cut in (0.1, 0.2, 0.3):
            ids = first(r, t["tick"], score, p["valid"] & (score >= cut))
            if len(ids) < 5:
                continue
            yes = targets[name][ids]
            ok = ids[yes]
            rows.append(
                dict(
                    split="teams",
                    test="cover_call",
                    scope="first",
                    label=name,
                    model="link",
                    n=len(ids),
                    hits=yes.sum(),
                    false=(~yes).sum(),
                    pred=score[ids].mean(),
                    rate=yes.mean(),
                    lead=np.median(dt[ok]) / 64 if len(ok) else None,
                    lead1=(dt[ok] >= 64).sum(),
                    won=targets["win"][ok].sum(),
                    threshold=cut,
                    **bootstrap(d, r[ids])(yes - score[ids]),
                )
            )
    for case, mask in dict(
        support=same & targets["survive"],
        trade=targets["revenge"] & (p["a"] == t["victim"]),
        escape=p["self_break"] & targets["survive"] & targets["save"] & targets["win"],
        lost=loss & ~targets["win"] & ~targets["survive"],
        mistaken=support & ~hit & ~targets["win"],
    ).items():
        for k in np.flatnonzero(mask & p["first"])[:2]:
            z = d.iloc[r[k]]
            print(
                "spectator",
                case,
                int(r[k]),
                z["map"],
                "round",
                int(z["round"]),
                "tick",
                t["tick"][k],
                "A,E",
                p["a"][k] + 1,
                p["e"][k] + 1,
                "B",
                np.flatnonzero(p["others"][k]) + 1,
                "lost",
                loss[k],
                "wall",
                p["wall"][k],
                "hit",
                p["hit"][k],
                "death",
                p["killed"][k],
                "help",
                p["help"][k],
                "by",
                p["owner"][k] + 1,
                "equalized",
                t["lag"][k],
                "response",
                t["response"][k],
                "won",
                targets["win"][k],
                flush=True,
            )


def cover_freeze(d, t):
    """Attribute static wall occlusion to pose changes. Freeze one
    endpoint at its original kill position/duck while updating the other.
    Require agreement on simultaneous start and end poses with cached
    original lines. Separate exclusive sufficiency from both/either.
    This tests geometry alone. Alternate trajectories remain unknown.
    """
    from recoverfield16 import rays

    p = t["focus"]
    ids = np.flatnonzero(p["valid"])
    a, e = p["a"][ids], p["e"][ids]
    m = len(ids)
    u = np.arange(m)
    old, new = t["x"][ids, 0], t["x"][ids, 1]
    a_only, e_only = old.copy(), old.copy()
    a_only[u, a] = new[u, a]
    e_only[u, e] = new[u, e]
    ix = np.tile(ids, 4)
    wall, _ = rays(
        d.iloc[t["r"][ix]].reset_index(drop=True), np.concatenate([old, new, a_only, e_only]), t["seconds"][ix]
    )
    start, end, a_block, e_block = ~wall.reshape(4, m, 10, 10)[:, u, e, a]
    assert not start.any()
    assert np.array_equal(end, p["wall"][ids])
    for key, mask in dict(
        self_break=end & a_block & ~e_block, enemy_break=end & e_block & ~a_block, both_break=end & (a_block == e_block)
    ).items():
        p[key] = np.zeros(len(t["r"]), bool)
        p[key][ids] = mask
    assert np.array_equal((p["self_break"] | p["enemy_break"] | p["both_break"])[ids], end)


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
    graph = cover_graph(t)
    cover_freeze(d, t)
    target = cover_facts(d, t, y)
    cover_forms = cover_adjust(d, t, target, rows)
    p = cover_refit(d, t, target, cover_forms, graph, rows)
    cover_examples(d, t, target, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "quartzview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
