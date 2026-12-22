"""Kornerupine. Can an early postplant fight draw a second CT in time?

Development only. Kalmia public-site predefuse clocks with >=2 CTs, >=1 T.
Require no CT gunfire in the preceding 0.5s, even by recently killed CTs.
No eligibility conditions depend on the future. Primary is held strict team
Brier for backup over the next 12s plus 4s follow-up, latest advance vs
the preceding second's motion on the same actors and current geometry.
Clean requires a first cross-team gun damage involving a unique CT in
[1,12]s with no intervening CT gunfire before 1s. Earlier, absent and tied
CT contacts are failures. Backup requires a different CT to discharge or
start the first defuse strictly after that damage within 4s. This does not
assert intent or a shared target. Effective requires a distinct CT to inflict
gun damage against any rival or start the first defuse in that interval.
Touch requires a different CT to start that flag after contact by round end.
Any such flag includes interrupted attempts. Round outcomes are CT wins.

Assume a shared public A/B site estimate and friendly telemetry including
kit, HP, position and estimated screens. Kalmia anonymous sound pulses
use 125ms bins with no corresponding in-range friendly report, 1100u steps
or 2000u gun emissions. Not actual hearing or proof of communications.
Nominal 40s timer, 5 vs 10s defuse and 200 units/s travel are proxies.
Route length to a public site footprint may underestimate actual paths.
The exact C4 coordinate determines the coarse site label only. No unseen
positions used for prediction. All probabilities are cross-fitted by
held series excluding both teams, event and map (strict), or allowing map
(teams), or by held map alone. Bootstrap by series, predictions fixed.

Team and name rows use ridge, predicting role deviations from uniform
on training clean exchanges only, holding team event risk fixed for name
scores. Logit forecasts use a fixed penalty and common tuning. Timer
adds non-kit margin features. Count gives every living CT the same
team-average kit bonus. Wrongkit rotates assignment among living CTs.
Schedule adds estimated earliest viable ordered CT duo, allowing two
seconds of recent progress, while swapped rotates both kits and motion
in these additional terms. Start is eventual defuse flag. Given scores
conditional conversion on clocks with a later flag (retrospective only).
Chain multiplies the two predictions on every clock. First means +3s.
Mixed means both a kit holder and a non-holder. Mixed_once selects the
first such eligible clock per round before any outcome conditioning.
All secondary measures exploratory. Gains are reductions in Brier, or
summed Brier including no event for identity. Calls use first threshold
crossing per round and show series intervals on observed rates. Lead
to earliest CT shot or opposing gun damage among hits, in seconds.
Printed CT numbers are side-local, 1-based. Clock in seconds, lags in ticks.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import norm
from exactbridge16 import partners
from fuseclock16 import rounds
from fusecover16 import RAW
from history16 import OUT, development
from kalmiaview16 import distances, extract
from perception16 import frame
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def labels(d, t, ii):
    with np.load(RAW) as cache:
        raw = cache["events"].astype(int)
    r, age = t["r"][ii], t["age"][ii]
    hp = raw[
        (raw[:, 4] == 1) & (raw[:, 5] == 0) & (raw[:, 2] >= 0) & (raw[:, 3] >= 0) & (raw[:, 2] // 5 != raw[:, 3] // 5)
    ]
    n = len(r)
    actor = np.full(n, -1)
    lead = np.full(n, 9999)
    first_hit = np.zeros(n, bool)
    harm = np.zeros(n, bool)
    notice = np.full(n, 9999)
    unique = np.zeros(n, bool)
    help_lag = lead.copy()
    other = actor.copy()
    touch = first_hit.copy()
    help_hp = first_hit.copy()
    active = first_hit.copy()
    for j, e in enumerate(ii):
        _, tick, a, b, *_ = hp[hp[:, 0] == r[j]].T
        tick = tick - int(age[j] * 64)
        delay = tick[tick > 0].min(initial=9999)
        firstfire = t["firetime"][e].min()
        notice[j] = min(delay, firstfire)
        if delay > 768:
            continue
        main = np.unique(np.maximum(a, b)[tick == delay]) - 5
        if len(main) != 1:
            continue
        i = main.item()
        assert t["valid"][e, i]
        unique[j] = True
        actor[j] = i
        lead[j] = delay
        hit = a[tick == delay] >= 5
        first_hit[j] = hit.all()
        harm[j] = (~hit).all()
        slider = t["name"][e]
        lag = t["delay"][e]
        touch[j] = slider >= 0 and slider != i and lag > delay
        hits = (a >= 5) & (a != i + 5) & (tick > delay) & (tick <= delay + 256)
        help_hp[j] = hits.any() or (touch[j] and lag <= delay + 256)
        active[j] = hits.any()
    # First discharge *after* contact counts even for a CT who fired before.
    for key, start, _, _x, events in rounds(d):
        for j in np.flatnonzero((key == r) & unique):
            e = ii[j]
            assert start + age[j] * 64 == t["tick"][e]
            k = int(age[j] * 64 + lead[j])
            action = events[k + 1 : k + 257, 5:, 4].copy()
            if not len(action):
                continue
            s = t["name"][e]
            dt = t["delay"][e] - lead[j]
            if touch[j] and dt <= len(action):
                action[dt - 1, s] = True
            action[:, actor[j]] = False
            if action.any():
                first_tick = action.any(1).argmax()
                help_lag[j] = first_tick + 1
                aid = np.flatnonzero(action[first_tick])
                other[j] = aid[0] if len(aid) == 1 else -2
    clean = unique & (notice >= 64)
    backup = clean & (help_lag <= 256)
    win = t["win"][ii]
    truth = dict(
        backup=backup,
        clean=clean,
        effective=clean & help_hp,
        second_hp=clean & active,
        touch=clean & touch,
        deal=clean & first_hit,
        take=clean & harm,
        convert=backup & win,
        win=win,
    )
    return truth, dict(actor=actor, other=other, lead=lead, notice=notice, help_lag=help_lag)


def prepare():
    d = development()[0]
    t = extract(d)
    ii = np.flatnonzero(~t["own"][:, :, 1, -1].any(1))
    y, z = labels(d, t, ii)
    direct, route, center = distances(d, t)
    direct, route, center = direct[ii], route[ii], center[ii]
    past = t["x"][ii]
    current = past[:, -1]
    sight = frame(current, current[:, :, 10] > 0)[1] & t["wall"][ii] & ~t["smoke"][ii] & (current[:, :, 14, None] <= 0)
    visible = sight[:, 5:, :5].any(-1)
    pos = past[:, :, 5:, :3]
    live = t["valid"][ii]
    ct = current[:, 5:]
    n = live.sum(1)
    opp = t["live"][ii, :5].sum(1)
    r = t["r"][ii]
    age = t["age"][ii].astype(float)
    e, i = np.where(live)
    c = np.arange(5)
    other = live[e] & (c != i[:, None])
    peer = np.where(other, (c - i[:, None]) % 5, 6).argmin(1)
    alt = np.zeros_like(live, int)
    alt[e, i] = peer

    def rotate(v):
        return v[np.arange(len(v))[:, None], alt]

    def pool(v):
        return (v * live).sum(1) / n

    def low(v):
        return np.where(live, v, 1e5).min(1)

    def high(v):
        return -low(-v.astype(float))

    def two(v):
        return np.sort(np.where(live, v, 1e5), axis=1)[:, :2]

    def both(v):
        return np.c_[pool(v), high(v)]

    def delta(v):
        return v[e, i] - pool(v)[e]

    def together(vs):
        return np.column_stack([delta(v.astype(float)) for v in vs])

    clock = age / 40
    amt = ct[:, :, 5] / 100
    kit = (ct[:, :, 15] > 0).astype(float)
    ready = (ct[:, :, 8] > 0) & (ct[:, :, 9] == 0)
    length = route[:, -1]
    offset = pos[:, -1] - center[:, None]
    dist = norm(offset)
    line = direct[:, -1]
    pair = norm(pos[:, -1, :, None] - pos[:, -1, None, :])
    nearest = np.where(live[:, None, :] & ~np.eye(5, dtype=bool), pair, np.inf).min(-1)
    base = np.c_[
        np.ones(len(r)),
        clock,
        clock**2,
        n,
        opp,
        n - opp,
        (n - opp) * clock,
        n > opp,
        n < opp,
        n >= 4,
        opp >= 4,
        opp == 1,
        pool(amt),
        low(amt),
        pool(ct[:, :, 7] / 5000),
        pool(ready),
        pool(ct[:, :, 14] > 0),
        pool(ct[:, :, 10]),
        both(visible),
    ]
    own = t["own"][ii]
    activity = np.c_[
        both(np.log1p(own[:, :, 0].sum(-1))),
        both(np.log1p(own[:, :, 1].sum(-1))),
        both((past[:, 1, 5:, 5] - ct[:, :, 5]) / 100),
    ]
    context = np.c_[
        base,
        activity,
        two(line) / 1000,
        two(length) / 1000,
        two(dist) / 1000,
        pool(dist) / 1000,
        pool(length) / 1000,
        low(nearest) / 1000,
        pool(nearest) / 1000,
        both(np.exp(-length / 500)),
        low(length) * clock / 1000,
        (live & (dist < 750)).sum(1),
    ]
    currentrole = together(
        [
            amt,
            ready,
            ct[:, :, 7] / 5000,
            visible,
            ct[:, :, 14] > 0,
            ct[:, :, 10],
            np.log1p(own[:, :, 0].sum(-1)),
            np.log1p(own[:, :, 1].sum(-1)),
            line / 1000,
            dist / 1000,
            length / 1000,
            np.exp(-length / 500),
            nearest / 1000,
        ]
    )
    reports = t["pulse"][ii]

    def sound(v):
        step, gun = np.log1p(v.sum(-1)).transpose(2, 0, 1)
        return np.c_[both(step), both(gun), pool(step > 0), pool(gun > 0)], together([step, gun])

    signals, listener = sound(reports[:, :, :, 2:])
    old, before = sound(reports[:, :, :, :2])
    _, wronghear = sound(rotate(reports[:, :, :, 2:]))
    kitpool = np.c_[pool(kit), high(kit), high(kit) * clock]

    def timing(k):
        run = length / 200
        eta = run + 10 - 5 * k
        slack = 40 - age[:, None] - eta
        margin = high(slack)
        spare = (slack > 2).astype(float)
        role = together([k, slack / 20, spare, k * (clock[:, None]), eta == low(eta)[:, None]])
        return np.c_[kitpool, margin / 20, margin < 2, margin < 6, pool(spare), high(k * np.exp(-length / 600))], role

    timing_team, timing_role = timing(kit)
    bad_team, bad_role = timing(rotate(kit))

    def moving(u, v, lost=False, flip=False):
        move = pos[:, v] - pos[:, u]
        yaw = past[:, v, 5:, 3]
        relative = center[:, None] - pos[:, v]
        face = np.cos(np.arctan2(relative[:, :, 1], relative[:, :, 0]) - np.deg2rad(yaw))
        closing = (norm(relative + move) - norm(relative)) / 225
        if lost:
            move, face, closing = map(rotate, [move, face, closing])
        speed = norm(move) / 225
        if flip:
            move = -move
        future = norm(offset + 3 * move)
        speedup = (dist - future) / 675
        velocity = np.c_[both(closing), both(speed), both(face), pool(speed < 0.10), pool(closing > 0.35)]
        intent = np.c_[
            two(future) / 1000,
            pool(speedup),
            both(speedup > 0.35),
            pool(future < 750),
            two(future)[:, 1] < 800,
            low(future) / 1000 * clock,
        ]
        role = together([closing, speed, face, speed < 0.10, closing > 0.35, future / 1000, speedup, future < 750])
        return np.c_[velocity, intent], role

    recent, action = moving(1, 4)
    lagged, history = moving(0, 1)
    assigned, assigned_role = moving(1, 4, True)
    reverse, back = moving(1, 4, False, True)
    team = dict(
        static=np.c_[context, timing_team, signals],
        bare=np.c_[context, recent, signals],
        no_motion=np.c_[context, timing_team],
        simple=context,
    )
    role = dict(
        static=np.c_[currentrole, timing_role, listener],
        bare=np.c_[currentrole, action, listener],
        no_motion=np.c_[currentrole, timing_role],
        simple=currentrole,
    )
    for k, a, b, cues, seen, timer, tk in [
        ("full", recent, action, signals, listener, timing_team, timing_role),
        ("stale", lagged, history, signals, listener, timing_team, timing_role),
        ("rotated", assigned, assigned_role, signals, wronghear, timing_team, timing_role),
        ("reverse", reverse, back, signals, listener, timing_team, timing_role),
        ("old", recent, action, old, before, timing_team, timing_role),
        ("wrongkit", recent, action, signals, listener, bad_team, bad_role),
        ("silent", recent, action, signals[:, :0], listener[:, :0], timing_team, timing_role),
    ]:
        team[k] = np.c_[context, timer, a, cues]
        role[k] = np.c_[currentrole, tk, b, seen]

    # Different ordered CTs to start and to reach a defuse.
    def assignment(k, vel):
        run = (length - 2 * vel).clip(min=0) / 200
        # The second must complete a defuse after first CT gets into range.
        spare = 40 - age[:, None, None] - np.maximum(run[:, :, None], run[:, None, :]) - 10 + 5 * k[:, None, :]
        mask = live[:, :, None] & live[:, None, :] & ~np.eye(5, dtype=bool)
        twoct = np.where(mask, spare, -99).max((1, 2))
        best = np.where(live, run, np.inf).argmin(1)
        runner = np.where(live & (np.arange(5) != best[:, None]), run + 10 - 5 * k, np.inf).argmin(1)
        ix = np.arange(len(best))
        pathgap = run[ix, runner] - run[ix, best]
        span = pair[ix, best, runner] / 1000
        return np.c_[
            twoct / 20,
            twoct < 0,
            twoct < 5,
            np.clip(twoct / 10, -1, 1),
            span,
            k[ix, best],
            k[ix, runner],
            pathgap / 5,
            pathgap < 2,
            amt[ix, best],
            amt[ix, runner],
            ready[ix, best],
            ready[ix, runner],
            period * span,
            period * (pathgap < 2),
        ]

    period = clock**2
    along = norm(pos[:, 1] - center[:, None]) - dist
    con = np.c_[context, kitpool, signals]
    tests = dict(
        fixed=con,
        current=team["full"],
        silent=team["silent"],
        no_kit=team["bare"],
        stale=team["stale"],
        rotate=team["rotated"],
        wrongkit=team["wrongkit"],
        schedule=np.c_[team["full"], assignment(kit, along)],
        swapped=np.c_[team["full"], assignment(rotate(kit), rotate(along))],
    )
    # No kit association, but same age transforms as in the full model.
    # Assign a common count-based duration, preserving team-level kit rate.
    generic = np.broadcast_to(pool(kit)[:, None], kit.shape)
    control = timing(np.zeros_like(kit))[0][:, 3:]
    tests["timer"] = np.c_[context, control, recent, signals]
    tests["count"] = np.c_[context, timing(generic)[0], recent, signals]
    tests["quantity"] = np.c_[context, control, kitpool, recent, signals]
    z.update(tests=tests, start=t["name"][ii] >= 0, owner=t["name"][ii], time=t["delay"][ii], valid=live)
    assert not np.any(y["win"] & ~z["start"])
    z.update(
        r=r,
        tick=t["tick"][ii],
        age=age,
        e=e,
        i=i,
        n=n,
        kit=kit,
        dist=dist,
        closing=(norm(pos[:, 1] - center[:, None]) - dist),
        steps=reports[:, :, :, 2:].sum(-1),
    )
    print("clocks rounds series", len(r), len(np.unique(r)), d.series.iloc[r].nunique())
    return d, z, y, team, role


def logistic(d, z, y, group, folds):
    """Penalized binary logits, no fitted transforms outside training."""
    from scipy.special import expit

    tests = z["tests"]
    targets = ["backup", "win"]
    outs = {k: {m: {} for m in tests} for k in folds}
    for name, x in tests.items():
        reg = np.eye(x.shape[1]) * 8
        reg[0, 0] = 0
        extended = name in ("current", "timer", "count", "wrongkit", "fixed", "silent")
        for label in targets + (["start", "given"] if extended else []):
            for split, lst in folds.items():
                pred = np.full(len(x), np.nan)
                for tr, te in lst:
                    mask = tr[group] & (z["start"] if label == "given" else True)
                    X = x[mask]
                    target = (z["start"] if label == "start" else y["win" if label == "given" else label])[mask]
                    beta = np.zeros(X.shape[1])
                    for _ in range(9):
                        p = expit(X @ beta)
                        step = np.linalg.solve((X.T * (p * (1 - p))) @ X + reg, X.T @ (target - p) - reg @ beta)
                        beta += step
                        if abs(step).max() < 1e-6:
                            break
                    pred[te[group]] = expit(x[te[group]] @ beta)
                assert np.isfinite(pred).all()
                outs[split][name][label] = pred
    return outs


def compare(d, z, y, split, p, rows):
    r = z["r"]
    ci = bootstrap(d, r)
    for label in ("backup", "win"):
        loss = {k: (v[label] - y[label]) ** 2 for k, v in p.items()}
        for model, v in p.items():
            ref = {"current": "fixed", "swapped": "schedule"}.get(model, "current")
            rows.append(
                dict(
                    split=split,
                    part="logit",
                    task=label,
                    model=model,
                    reference=ref,
                    n=len(r),
                    rounds=len(np.unique(r)),
                    rate=y[label].mean(),
                    pred=v[label].mean(),
                    brier=loss[model].mean(),
                    **ci(loss[ref] - loss[model]),
                )
            )
        for model in ("fixed", "current", "schedule"):
            q = p[model][label]
            for threshold in (0.5,):
                h = first(r, z["tick"], q, q >= threshold)
                if len(h) < 8:
                    continue
                a = bootstrap(d, r[h])(y[label][h].astype(float))
                ok = h[y[label][h]]
                rows.append(
                    dict(
                        split=split,
                        part="logit_call",
                        task=label,
                        model=model,
                        n=len(h),
                        rounds=len(np.unique(r)),
                        cut=threshold,
                        hits=len(ok),
                        rate=y[label][h].mean(),
                        low=a["low"],
                        high=a["high"],
                        pred=q[h].mean(),
                        win=y["win"][h].mean(),
                        lead=np.median(z["notice"][ok]) / 64 if label == "backup" and len(ok) else np.nan,
                        backup=y["backup"][h].sum(),
                        effective=y["effective"][h].sum(),
                        touch=y["touch"][h].sum(),
                        early=(z["notice"][h] < 64).sum(),
                        no_contact=(~y["clean"][h] & (z["notice"][h] >= 64)).sum(),
                        isolated=(y["clean"][h] & ~y["backup"][h]).sum(),
                    )
                )

    mixed = ((z["kit"] * z["valid"]).sum(1) > 0) & ((z["kit"] * z["valid"]).sum(1) < z["n"])
    once = np.zeros(len(r), bool)
    once[first(r, z["tick"], np.zeros(len(r)), mixed)] = True
    for outcome in ("start", "given", "chain", "direct"):
        for scope, keep in {"all": r >= 0, "first": z["age"] == 3, "mixed": mixed, "mixed_once": once}.items():
            if outcome == "given":
                keep = keep & z["start"]
            if scope == "first" and outcome not in ("chain", "direct"):
                continue
            base = y["win"] if outcome != "start" else z["start"]
            est = {
                k: (v["start"] * v["given"] if outcome == "chain" else v["win" if outcome == "direct" else outcome])
                for k, v in p.items()
                if "start" in v
            }
            truth = base[keep]
            interval = bootstrap(d, r[keep])
            reference = p["current"]["win"] if outcome == "chain" else est["current"]
            for k, v in est.items():
                if scope != "all" and k not in ("current", "wrongkit", "count"):
                    continue
                sq = (v[keep] - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        part=scope,
                        task=outcome,
                        model=k,
                        reference="current_direct" if outcome == "chain" else "current",
                        n=keep.sum(),
                        rounds=len(np.unique(r[keep])),
                        rate=truth.mean(),
                        pred=v[keep].mean(),
                        brier=sq.mean(),
                        **interval((reference[keep] - truth) ** 2 - sq),
                    )
                )


def predict(d, z, y, team, role):
    r, e, i = z["r"], z["e"], z["i"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for ff in folds.values():
        np.testing.assert_array_equal(sum(te.astype(int) for tr, te in ff), np.ones(len(idx)))
    rates = {k: {} for k in folds}
    names = {k: {} for k in folds}
    truth = np.column_stack(list(y.values())).astype(float)
    offset = 1 / z["n"][e]
    actor = i == z["actor"][e]
    for name, x in team.items():
        assert np.isfinite(x).all()
        for split, values in ridge(x, truth, r >= 0, g, folds, 35, True).items():
            rates[split][name] = dict(zip(y, values.clip(0, 1).T, strict=True))
    for name, x in role.items():
        assert np.isfinite(x).all()
        for split, values in ridge(x, (actor - offset)[:, None], y["clean"][e], g[e], folds, 25).items():
            m = (values[:, 0] + offset).clip(0.005, 1)
            share = np.zeros((len(r), 5))
            share[e, i] = m / np.bincount(e, m)[e]
            np.testing.assert_allclose(share.sum(1), 1)
            names[split][name] = share
    sensitivity = logistic(d, z, y, g, folds)
    for split in folds:
        yield split, rates[split], names[split], sensitivity[split]


def evaluate(d, z, y, team, role, split, rows):
    r = z["r"]
    ci = bootstrap(d, r)
    rounds = len(np.unique(r))
    seq = np.arange(len(r))
    actual = seq[:, None] * 0 + np.arange(5) == z["actor"][:, None]
    for target in y:
        truth = y[target]
        sq = {k: (p[target] - truth) ** 2 for k, p in team.items()}
        for k, p in team.items():
            if target not in ("backup", "effective", "win") and k not in ("full", "static"):
                continue
            ref = "stale" if k == "full" else "full"
            rows.append(
                dict(
                    split=split,
                    part="team",
                    task=target,
                    model=k,
                    reference=ref,
                    n=len(r),
                    rounds=rounds,
                    rate=truth.mean(),
                    pred=p[target].mean(),
                    brier=sq[k].mean(),
                    **ci(sq[ref] - sq[k]),
                )
            )
    distance = np.where(z["valid"], z["dist"], np.inf)
    role = dict(
        role, uniform=z["valid"] / z["n"][:, None], nearest=(distance == distance.min(1, keepdims=True)).astype(float)
    )
    role["nearest"] /= role["nearest"].sum(1, keepdims=True)
    for label in ("clean", "backup", "effective"):
        truth = actual & y[label][:, None]
        # Fixed full team risk. Score all slots plus the no-event class.
        q = team["full"][label]
        sq = {k: ((p * q[:, None] - truth) ** 2).sum(1) + (q - y[label]) ** 2 for k, p in role.items()}
        for k, p in role.items():
            if label == "effective" and k not in ("full", "uniform", "nearest"):
                continue
            ref = "stale" if k == "full" else "full"
            possible = p == p.max(1, keepdims=True)
            correct = (truth * possible).sum(1) / possible.sum(1)
            rows.append(
                dict(
                    split=split,
                    part="name",
                    task=label,
                    model=k,
                    reference=ref,
                    n=len(r),
                    rounds=rounds,
                    rate=truth.any(1).mean(),
                    brier=sq[k].mean(),
                    top=correct.sum() / truth.sum(),
                    **ci(sq[ref] - sq[k]),
                )
            )
    for target in ("clean", "backup", "win"):
        for model in ("static", "silent", "full"):
            if target not in ("backup", "clean") and model != "full":
                continue
            for named in [False, True] if target != "win" else [False]:
                matrix = role[model]
                top = matrix.argmax(1)
                q = team[model][target] * (matrix.max(1) if named else 1)
                hit = y[target] & (top == z["actor"] if named else True)
                for thr in [0.2] if named else [0.35, 0.5]:
                    h = first(r, z["tick"], q, q >= thr)
                    if len(h) < 8:
                        continue
                    ok = h[hit[h]]
                    interval = bootstrap(d, r[h])(hit[h].astype(float))
                    row = dict(
                        split=split,
                        part="named_call" if named else "call",
                        task=target,
                        model=model,
                        n=len(h),
                        rounds=rounds,
                        cut=thr,
                        rate=hit[h].mean(),
                        pred=q[h].mean(),
                        low=interval["low"],
                        high=interval["high"],
                        hits=len(ok),
                        win=y["win"][h].mean(),
                        positives=len(np.unique(r[y[target]])),
                        backup=y["backup"][h].sum(),
                        effective=y["effective"][h].sum(),
                        touch=y["touch"][h].sum(),
                        first_deal=y["deal"][h].sum(),
                        first_take=y["take"][h].sum(),
                        early=(z["notice"][h] < 64).sum(),
                        no_contact=(~y["clean"][h] & (z["notice"][h] >= 64)).sum(),
                        isolated=(y["clean"][h] & ~y["backup"][h]).sum(),
                    )
                    if len(ok) and target != "win":
                        row.update(
                            lead=np.median(z["notice"][ok]) / 64,
                            contact=np.median(z["lead"][ok]) / 64,
                            hit_win=y["win"][ok].mean(),
                        )
                    rows.append(row)
                    if split == "strict" and model == "full" and target == "backup" and thr == (0.2 if named else 0.5):
                        for keep in (hit[h] & y["win"][h] & y["effective"][h], ~hit[h] & ~y["win"][h]):
                            if not keep.any():
                                continue
                            j = h[keep][q[h][keep].argmax()]
                            s = d.iloc[r[j]]
                            print(
                                "named" if named else "team",
                                s.demo,
                                s["round"],
                                z["age"][j],
                                z["tick"][j],
                                q[j],
                                "pred first",
                                top[j] + 1,
                                "actual",
                                z["actor"][j] + 1,
                                z["other"][j] + 1,
                                "lag",
                                z["notice"][j],
                                z["lead"][j],
                                z["help_lag"][j],
                                "outcome",
                                *[int(y[f][j]) for f in ("backup", "effective", "touch", "win")],
                            )
                            print(
                                "kit",
                                z["kit"][j],
                                "dist",
                                z["dist"][j].astype(int),
                                "progress",
                                z["closing"][j].astype(int),
                                "step gun",
                                z["steps"][j, top[j]],
                            )


def main():
    d, z, y, team, role = prepare()
    rows = []
    for split, p, m, alt in predict(d, z, y, team, role):
        compare(d, z, y, split, alt, rows)
        evaluate(d, z, y, p, m, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "kornerupineview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
