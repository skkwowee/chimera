"""Who can protect the C4 carrier at a preplant injury?

Choose a threatening living defender using distance and projected sight,
with no access to future events. A race compares first gun damage by this
defender to the carrier, by the carrier to this defender, or by a living
escort to this defender in ticks 1..192. End the race at carrier death,
keeping hits on the death tick. Count absent and tied events
as misses for the directional calls. An escort winning this race can still be returning fire
against themselves. Proactive here means earlier in the specified race.
Reply requires the defender to win the race and escort gun damage to that CT strictly after their first hit
on the carrier and within 128 ticks, including after the carrier dies.
Trade requires this CT to kill the carrier by 192 and an escort to kill
the CT in the following 128 ticks, both by firearm.

Inventory and position are spectator information. A shot, step or
possible sight line establishes neither perception nor intent. An assist
can coexist with losing the carrier. Repeated injuries may share events.
Refits exclude both teams, event and map. Series intervals hold scores
fixed. Death and plant tests include a fixed arithmetic blend with frozen
strict holder scores only at evaluation. No held scores enter training.
The plant event is completion by 15 seconds by any teammate. The carrier
forecast is death from any cause by 5 seconds, whether or not the attack
was successful. Fit conditional plant outcomes within each fold under
both possible carrier fates and average using frozen holder death risk.
Replace this risk by a living ally's or the team's mean as controls.
A separate two_way score adds two binary heads for plant before or on
the carrier death tick and plant later, clipping excess mass. A player
can hand off the C4 so a later plant need not involve a pickup on death.

Near means <=850 path units from the closer static footprint. Contest
requires a static clear ray from defender to carrier now or under straight
motion at 0.25 or 0.50s. Clean means no opposing firearm damage to or
by the chosen defender in the prior second including the current tick.
Wrong rotates just escort headings among live escorts. Reverse flips
projected sightlines and signed closing of the proposed escort. Named
and timely always score the helper selected using factual motion.
For rank tests the person named varies per rule. Accuracy gains score
all eligible rows including misses, with series and round weights.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights
from reefhelp16 import flash
from scipy.optimize import minimize
from scipy.special import expit


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None].clip(min=1)


def cohort():
    z = read()
    files = {}
    for key, name in [("bomb", "grovebomb"), ("net", "grovenet-strict-holder")]:
        with np.load(OUT / (name + "-local.npz")) as f:
            for j in ("r", "tick"):
                np.testing.assert_array_equal(f[j], z[j])
            fields = ["carry", "active", "zone", "path", "delay"] if key == "bomb" else ["plant224", "actor224"]
            files[key] = {k: f[k] for k in fields}
    live = z["live"]
    take = files["bomb"]["carry"].any(1) & (live[:, :5].sum(1) > 1) & live[:, 5:].any(1)

    def select(x):
        return {k: v[take] for k, v in x.items()}

    b = select(files["bomb"])
    z = select(z)
    c = b["carry"].argmax(1)
    u = np.arange(len(c))
    f = select(files["net"])
    hold = dict(death=f["actor224"][u, c, 2, 0], plant=f["plant224"])
    live_t = z["live"].copy()
    live_t[:, 5:] = False
    risk = f["actor224"][:, :, 2, 0]
    hold["ally"] = risk[u, rotate(live_t)[u, c]]
    hold["average"] = (risk * live_t).sum(1) / live_t.sum(1)
    with np.load(OUT / "grovegrid-local.npz") as data:
        np.testing.assert_array_equal(data["plant"][take] <= 960, b["delay"] <= 15)
    return z, b, c, hold


def design(z, b, c):
    u = np.arange(len(c))
    cur = z["x"][:, -1]
    old = z["x"][:, 1]
    pos = cur[:, :, :3]
    prior = old[:, :, :3]
    live = z["live"]
    allies = live.copy()
    allies[:, 5:] = False
    allies[u, c] = False
    foe = live.copy()
    foe[:, :5] = False
    k = rotate(allies)
    aim = np.exp(-degrees(cur) / 20)
    earlier = np.exp(-degrees(old) / 20)
    blind = flash(z)
    ray = z["wall"][:, 1] & ~z["screen"][:, 1] & ~blind[:, :, None]
    line = z["line"][:, :2].mean(1)
    back = z["line"][:, 2:].mean(1)
    route = b["path"]
    site = route[u, :, 1, c].argmin(1)
    reach = route[u, site, 1]
    move = (route[u, site, 0] - reach).clip(-130, 130) / 130
    access = np.exp(-reach / 750)
    gap = norm(pos - pos[u, c, None])
    loc = np.exp(-gap / 800)
    angle = aim[u, :, c]
    now = ray[u, :, c]
    look = line[u, :, c]
    power = loc * (0.1 + angle) * (1 + 4 * now + 2 * look) + 0.2 * look + 0.3 * now
    a = (power * foe).argmax(1)
    assert foe[u, a].all()
    near = norm(pos - pos[u, a, None])
    close = np.exp(-near / 850)
    fire = z["emit"][:, 1, :, 0] > 0
    step = z["emit"][:, 1, :, 1] > 0
    fired = z["emit"][:, 0, :, 0] > 0
    incoming = z["damage"][:, 1].sum(1) > 0
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0)

    def peak(value, mask=allies):
        return (value * mask).max(1)

    base = [
        (z["tick"] - z["start"]) / 64,
        z["dmg"],
        z["i"] < 5,
        allies.sum(1),
        foe.sum(1),
        b["active"][u, c],
        b["zone"][u, c],
        gap[u, a] / 2000,
        loc[u, a],
        peak(loc, foe),
        power[u, a],
        (foe * now).sum(1),
        (foe * power).sum(1),
        peak(loc),
        peak(close),
        peak(close * loc),
        peak(access),
        peak(access, foe),
        (access * allies).sum(1),
        (access * foe).sum(1),
        (fire * allies).sum(1),
        (step * allies).sum(1),
        (fire * foe).sum(1),
    ]
    for i, j in [(c, a), (a, c)]:
        base.extend(
            [
                i == z["i"],
                i == z["j"],
                cur[u, i, 5] / 100,
                cur[u, i, 7] / 5000,
                ready[u, i],
                blind[u, i],
                fire[u, i],
                step[u, i],
                incoming[u, i],
                fired[u, i],
                move[u, i],
                reach[u, i] / 2000,
                access[u, i],
                aim[u, i, j],
                earlier[u, i, j],
                ray[u, i, j],
                line[u, i, j],
                aim[u, i, j] * ray[u, i, j],
                z["damage"][u, 1, i, j] > 0,
            ]
        )
    sep = 1 - (unit(pos - pos[u, a, None]) * unit(pos[u, c, None] - pos[u, a, None])).sum(2)
    closing = (norm(prior - prior[u, a, None]) - near).clip(-240, 240) / 240
    prior_damage = z["damage"].sum(1)
    old_out = prior_damage[u, :, a]
    old_in = prior_damage[u, a]
    engaged = (old_out + old_in) > 0
    clean = ~engaged.any(1)
    old_ray = z["wall"][:, 0] & ~z["screen"][:, 0]
    touch = peak(engaged)
    base.extend(
        [
            peak(old_out),
            peak(old_in),
            peak(engaged * close),
            peak(fire * close),
            peak(fired * close),
            peak(step * close),
            peak(ready * close),
            peak(earlier[u, :, a] * close),
            peak(earlier[u, :, a] * old_ray[u, :, a]),
            peak(old_ray[u, :, a]),
            touch,
            peak(move * access),
            peak(close * sep),
            peak(close * closing),
            peak(access * close),
            peak(ready * loc),
            peak(close * blind),
            (access * foe).sum(1) * access[u, c],
            (access * allies).sum(1) * access[u, c],
            access[u, c] ** 2,
            access[u, c] * move[u, c],
            access[u, c] * b["zone"][u, c],
            (live[:, :5] * cur[:, :5, 5]).sum(1) / 100,
            (live[:, 5:] * cur[:, 5:, 5]).sum(1) / 100,
        ]
    )
    prior_near = np.exp(-norm(prior - prior[u, a, None]) / 850)
    prior_score = (0.1 + 0.9 * prior_near) * (0.2 + 0.8 * earlier[u, :, a]) * (0.2 + old_ray[u, :, a])
    choices = {
        "closest": (close * allies).argmax(1),
        "prior": (prior_score * allies).argmax(1),
        "ongoing": ((engaged + close) * allies).argmax(1),
        "instant": ((0.1 + 0.9 * close) * (0.2 + 0.8 * aim[u, :, a]) * (0.2 + ray[u, :, a]) * allies).argmax(1),
    }

    def escort(control):
        pose = cur.copy()
        if control == "wrong":
            pose[:, :, 3:5] = cur[u[:, None], k, 3:5]
        focus = np.exp(-degrees(pose)[u, :, a] / 20)
        out = ray[u, :, a].astype(float)
        adv = (back if control == "reverse" else line)[u, :, a]
        seen = aim[u, a] * ray[u, a]
        raw = (0.2 + 0.8 * focus) * (0.1 + 0.9 * close)
        weight = raw * (0.2 + out + 0.8 * adv)
        h = (weight * allies).argmax(1)
        assert allies[u, h].all()
        context = [
            peak(raw),
            peak(out),
            peak(out * focus),
            peak(seen),
            peak(raw * out),
            peak(raw * out * sep),
            peak(loc * out),
            peak(close * out),
            peak(raw * fire),
            peak(raw * ready),
            peak(out * seen),
            (out * allies).sum(1),
            peak(out * access),
        ]
        extra = [
            peak(adv),
            peak(adv * raw),
            peak(adv * focus),
            peak(adv * sep),
            peak(adv * loc),
            peak(adv * raw * sep),
            peak(adv * raw * fire),
            peak(adv * raw * ready),
            peak(adv * raw * (~fire)),
            peak(weight) * power[u, a],
            peak(weight),
            peak(weight * access),
            peak(weight * loc),
            peak(weight * seen),
        ]
        for val in (
            loc,
            close,
            ready,
            seen,
            fire,
            step,
            incoming,
            focus,
            sep,
            access,
            move,
            closing,
            cur[:, :, 5] / 100,
            cur[:, :, 7] / 5000,
        ):
            extra.append(val[u, h])
        if control == "reverse":
            extra[-4] *= -1
        extra.extend(
            [
                old_out[u, h],
                old_in[u, h],
                near[u, h] / 2000,
                earlier[u, h, a],
                (adv * raw * sep)[u, h],
                (adv * raw * loc)[u, h],
                (adv * raw * close)[u, h],
                peak(adv * raw * engaged),
                peak(adv * raw * step),
                peak(adv * raw * earlier[u, :, a]),
            ]
        )
        return np.column_stack(context), np.column_stack(extra), h, weight[u, h]

    team = np.column_stack(base)
    X = {"pair": team}
    for key in ("full", "wrong", "reverse"):
        static, dyn, h, w = escort(key)
        if key == "full":
            X["static"] = np.c_[team, static]
            chosen = h
            quality = w
            choices["rotate"] = k[u, h]
        X[key] = np.c_[team, static, dyn]
        choices[key] = h
    return X, dict(
        **{"pick_" + key: val for key, val in choices.items()},
        clean=clean,
        a=a,
        h=chosen,
        quality=quality,
        range=reach[u, c],
        exposed=now[u, a] | (look[u, a] > 0),
        close=gap[u, a],
        quiet=~fire[u, chosen] & ~fired[u, chosen],
        wide=sep[u, chosen] >= 0.5,
        plural=allies.sum(1) >= 2,
    )


def truth(z, b, c, m):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    u = np.arange(len(c))
    a = m["a"]
    t = z["died"][u, c]
    s = z["died"][u, a]
    killer = z["killer"][u, c]
    returner = z["killer"][u, a]
    trade = (killer == a) & (t <= 192) & (s > t) & (s <= t + 128) & (returner >= 0) & (returner != c)
    d = np.full((len(c), 10), 999)
    threat = np.full_like(t, 999)
    loss15 = np.full(len(c), 9999)
    reply = np.zeros(len(c), bool)
    after = np.zeros(len(c), bool)
    for k, (p, tick, v, e) in enumerate(zip(z["r"], z["tick"], c, a, strict=True)):
        lo, hi = np.searchsorted(events[:, 0], [p, p + 1])
        _, clock, i, j, gun, kind, amount = events[lo:hi].T
        lag = clock - tick
        hit = (kind == 0) & (gun == 1) & (amount > 0) & (lag > 0) & (lag <= 320)
        lost = (kind == 1) & (j == v) & (lag > 0) & (lag <= 960)
        loss15[k] = lag[lost].min(initial=9999)
        attack = hit & (i == e) & (j == v) & (lag <= 192)
        threat[k] = lag[attack].min(initial=999)
        response = hit & (i >= 0) & (i < 5) & (j == e)
        first = response & (lag <= 192) & (lag <= t[k])
        np.minimum.at(d[k], i[first], lag[first])
        support = response & (i != v) & (lag > threat[k]) & (lag <= threat[k] + 128)
        reply[k] = support.any()
        after[k] = support.any() and lag[support].min() > t[k]
    direct = d[u, c].copy()
    d[u, c] = 999
    escort = d.min(1)
    earliest = np.minimum.reduce([direct, escort, threat])
    ties = (earliest < 999) & ((np.column_stack([direct, escort, threat]) == earliest[:, None]).sum(1) > 1)
    ally = escort < np.minimum(direct, threat)
    self_first = direct < np.minimum(escort, threat)
    enemy = threat < np.minimum(escort, direct)
    named = ally & (d[u, m["h"]] == escort) & ((d == escort[:, None]).sum(1) == 1)
    assert not (ally & enemy).any()
    assert not ((d < 999) & ~z["live"]).any()
    np.testing.assert_array_equal(loss15 <= 320, t <= 320)
    plant = b["delay"] <= 15
    before = plant & (b["delay"] * 64 <= loss15)
    plant_later = plant & (b["delay"] * 64 > loss15)
    exact = plant & (b["delay"] * 64 == loss15)
    print("plant tie", exact.sum())
    assert np.array_equal(before | plant_later, plant)
    outcome = dict(
        escort=ally,
        enemy=enemy,
        self_first=self_first,
        named=named,
        timely=named & (escort >= 32),
        reply=reply & enemy,
        trade=trade,
        death=t <= 320,
        plant=plant,
        plant_first=before,
        plant_later=plant_later,
        lost_no_plant=(loss15 <= 960) & ~plant,
        delay_escort=ally & (escort >= 32),
    )
    stats = dict(
        actor=np.where(ally & ((d == escort[:, None]).sum(1) == 1), d.argmin(1), -1),
        t=t,
        s=s,
        escort=escort,
        threat=threat,
        ties=ties,
        after=after & enemy,
        frag=(killer == a) & (t <= 192),
        event=earliest,
        stop=(returner >= 0) & (returner != c) & (s < t) & (s <= 192),
    )
    return outcome, stats


def logistic(x, y, xt):
    reg = 90.0
    mu = x.mean(0)
    scale = x.std(0).clip(0.08)
    x = np.c_[np.ones(len(x)), ((x - mu) / scale).clip(-5, 5)]
    xt = np.c_[np.ones(len(xt)), ((xt - mu) / scale).clip(-5, 5)]
    p = x.shape[1]
    # Precondition all binary heads from the same Gram matrix.
    penalty = np.eye(p) * reg
    penalty[0, 0] = 0
    H = np.linalg.inv(np.linalg.cholesky(x.T @ x * 0.10 + penalty)).T
    x = x @ H
    P = H.T @ penalty @ H
    target = x.T @ y

    def fun(v):
        w = v.reshape(p, -1)
        z = x @ w
        damp = P @ w
        val = np.logaddexp(z, 0).sum() + ((0.5 * damp - target) * w).sum()
        grad = x.T @ expit(z) - target + damp
        return val, grad.ravel()

    opt = minimize(fun, np.zeros(target.size), method="L-BFGS-B", jac=True, options={"maxiter": 130, "ftol": 1e-10})
    assert opt.success and np.abs(opt.jac).max() < 0.04
    return expit(xt @ H @ opt.x.reshape(p, -1))


def fit(d, z, X, y):
    Y = np.column_stack(list(y.values())).astype(float)
    pred = {key: np.full(Y.shape, np.nan) for key in X}
    for n, (tr, te) in enumerate(partners(d, z["r"], 0, "both", True)):
        for k, x in X.items():
            pred[k][te] = logistic(x[tr], Y[tr], x[te])
        if n % 20 == 0:
            print(n, flush=True)
    assert all(np.isfinite(x).all() for x in pred.values())
    return {k: dict(zip(y, v.T, strict=True)) for k, v in pred.items()}


def classify(d, z, X, y, hold, p, m, b, c):
    # Fit conditional plant heads on observed 5s outcomes only in the training set.
    # Expose both worlds for held players. Integrate their held actor hazard.
    u = np.arange(len(c))
    tag = b["active"][u, c]
    context = np.column_stack(
        [
            np.ones(len(u)),
            np.exp(-m["range"] / 850),
            tag,
            z["live"][:, :5].sum(1) / 5,
            z["live"][:, 5:].sum(1) / 5,
            (z["tick"] - z["start"]) / 6400,
            z["x"][u, -1, c, 5] / 100,
            m["exposed"],
        ]
    )
    out = {}
    for key in ("pair", "full", "wrong"):
        x = X[key]
        label = y["death"].astype(float)
        obs = np.c_[x, label[:, None] * context]
        yhat = np.full((len(label), 2), np.nan)
        for train, test in partners(d, z["r"], 0, "both", True):
            test_x = np.r_[np.c_[x[test], np.zeros_like(context[test])], np.c_[x[test], context[test]]]
            res = logistic(obs[train], y["plant"][train, None].astype(float), test_x)
            yhat[test] = res.reshape(2, -1).T
        assert np.isfinite(yhat).all()
        out["integrate_" + key] = yhat[:, 0] + hold["death"] * (yhat[:, 1] - yhat[:, 0])
        if key == "pair":
            for alternative in ("ally", "average"):
                out[alternative] = yhat[:, 0] + hold[alternative] * (yhat[:, 1] - yhat[:, 0])
            out["internal"] = yhat[:, 0] + p[key]["death"] * (yhat[:, 1] - yhat[:, 0])
    return out


def masks(z, m):
    near = m["range"] <= 850
    now = m["exposed"]
    all_rows = np.ones(len(near), bool)

    def initial(use):
        flag = np.zeros(len(use), bool)
        flag[first(use, z["r"], z["tick"])] = True
        return flag

    return dict(
        all=all_rows,
        first=initial(all_rows),
        near=near,
        near_first=initial(near),
        contest=near & now,
        clean=near & m["clean"],
        fresh=near & m["clean"] & now,
        hidden=near & ~now,
        quiet=near & m["quiet"],
        plural=near & m["plural"],
        wide=near & m["wide"] & now,
    )


def report(d, z, b, c, hold, m, y, stats, p, integrated):
    rows = []
    frame = d.iloc[z["r"]].reset_index(drop=True)
    for scope, sel in masks(z, m).items():
        f = frame[sel]
        w = weights(f)

        def count(flag, sel=sel):
            return int(np.sum(sel & flag))

        rows.append(
            dict(
                section="audit",
                scope=scope,
                n=len(f),
                rounds=len(np.unique(z["r"][sel])),
                **{k: count(val) for k, val in y.items()},
                **{k: count(stats[k]) for k in ["ties", "frag", "stop", "after"]},
                lost_despite=count(y["escort"] & y["death"]),
                planted_despite=count(y["death"] & y["plant"]),
                safe_and_plant=count(y["escort"] & ~y["death"] & y["plant"]),
            )
        )
        if scope in ("near", "near_first", "clean", "contest", "plural", "quiet"):
            for key in ("closest", "prior", "ongoing", "instant", "rotate", "wrong", "reverse"):
                chosen = (stats["actor"] == m["h"])[sel]
                other = (stats["actor"] == m["pick_" + key])[sel]
                ci = compare(f, chosen.astype(float) - other, w)
                rows.append(
                    dict(
                        section="rank",
                        scope=scope,
                        n=len(f),
                        task="identity",
                        ref=key,
                        model="full",
                        available=count(stats["actor"] >= 0),
                        correct=chosen.sum(),
                        baseline_hits=other.sum(),
                        gain=w @ (chosen.astype(float) - other),
                        low=ci["series_low"],
                        high=ci["series_high"],
                    )
                )
        for task in y:
            if scope not in ("all", "first", "near", "near_first") and task not in (
                "escort",
                "enemy",
                "death",
                "plant",
            ):
                continue
            yh = {k: model[task] for k, model in p.items()}
            tests = [("pair", "full"), ("static", "full"), ("wrong", "full"), ("reverse", "full")]
            if task == "plant":
                yh.update(integrated)
                tests.extend(
                    [
                        ("holder", "pair"),
                        ("holder", "integrate_pair"),
                        ("holder", "integrate_full"),
                        ("pair", "integrate_pair"),
                        ("full", "integrate_full"),
                        ("integrate_pair", "integrate_full"),
                        ("integrate_wrong", "integrate_full"),
                        ("internal", "integrate_pair"),
                        ("ally", "integrate_pair"),
                        ("average", "integrate_pair"),
                    ]
                )
                yh["two_way"] = np.clip(p["full"]["plant_first"] + p["full"]["plant_later"], 0, 1)
                yh["simple"] = np.clip(p["pair"]["plant_first"] + p["pair"]["plant_later"], 0, 1)
                tests.extend([("full", "two_way"), ("holder", "two_way"), ("simple", "two_way")])
            if task in hold:
                yh.update(
                    holder=hold[task],
                    blend=0.75 * hold[task] + 0.25 * yh["full"],
                    weak=0.75 * hold[task] + 0.25 * yh["pair"],
                )
                tests.extend([("holder", "full"), ("holder", "blend"), ("weak", "blend")])
            if scope not in ("all", "near"):
                tests = [
                    t
                    for t in tests
                    if t[0] in ("pair", "wrong")
                    or t
                    in [
                        ("holder", "blend"),
                        ("holder", "integrate_pair"),
                        ("integrate_pair", "integrate_full"),
                        ("ally", "integrate_pair"),
                        ("average", "integrate_pair"),
                    ]
                ]
            if scope in ("wide", "hidden", "plural", "quiet") and task != "escort":
                continue
            for ref, key in tests:
                v = y[task][sel]
                old = (v - yh[ref][sel]) ** 2
                loss = (v - yh[key][sel]) ** 2
                ci = compare(f, old - loss, w)
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        n=len(f),
                        task=task,
                        ref=ref,
                        model=key,
                        baseline=w @ old,
                        brier=w @ loss,
                        gain=w @ (old - loss),
                        rate=w @ v,
                        forecast=w @ yh[key][sel],
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series_up=ci["series_up"],
                    )
                )
    for task in ("escort", "enemy", "named", "timely", "delay_escort"):
        for key in ("pair", "full", "wrong"):
            for condition in ("near", "clean", "contest"):
                for level in (0.1, 0.2, 0.3) if task in ("timely", "delay_escort") else (0.2, 0.4, 0.6):
                    p0 = p[key][task]
                    ix = first(masks(z, m)[condition] & (p0 >= level), z["r"], z["tick"])
                    if not len(ix):
                        continue
                    good = y[task][ix]
                    lag = stats["event"][ix][good]
                    rows.append(
                        dict(
                            section="call",
                            scope=condition,
                            n=len(ix),
                            task=task,
                            model=key,
                            threshold=level,
                            forecast=p0[ix].mean(),
                            rate=good.mean(),
                            correct=good.sum(),
                            miss=(~good).sum(),
                            lead32=(lag >= 32).sum(),
                            lead64=(lag >= 64).sum(),
                            median=np.median(lag) / 64 if good.any() else np.nan,
                            carrier_loss=y["death"][ix].sum(),
                            prior_free=m["clean"][ix].sum(),
                            safe=(good & ~y["death"][ix]).sum(),
                            plant=y["plant"][ix].sum(),
                        )
                    )
    eligibility = masks(z, m)["near"]
    candidates = dict(holder=hold["plant"], direct=p["pair"]["plant"], integrate_pair=integrated["integrate_pair"])
    for key, prob in candidates.items():
        for threshold in (0.4, 0.6, 0.8):
            ix = first(eligibility & (prob >= threshold), z["r"], z["tick"])
            hit = y["plant"][ix]
            delay = b["delay"][ix][hit]
            rows.append(
                dict(
                    section="plant_call",
                    scope="near",
                    model=key,
                    task="plant",
                    n=len(ix),
                    threshold=threshold,
                    rate=hit.mean(),
                    forecast=prob[ix].mean(),
                    correct=hit.sum(),
                    miss=(~hit).sum(),
                    median=np.median(delay),
                    lead5=(delay >= 5).sum(),
                    lead10=(delay >= 10).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "havenbomb.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "near") & (table.section == "score") & table.ref.isin(["pair", "holder", "wrong"]),
            ["task", "model", "ref", "rate", "baseline", "brier", "gain", "low", "high"],
        ]
        .round(5)
        .to_string(index=False)
    )
    print(table[table.section == "audit"].dropna(axis=1).to_string(index=False))


def main():
    d = development()[0]
    z, b, c, hold = cohort()
    X, m = design(z, b, c)
    y, stats = truth(z, b, c, m)
    print({k: v.sum() for k, v in y.items()}, flush=True)
    p = fit(d, z, X, y)
    integrated = classify(d, z, X, y, hold, p, m, b, c)
    report(d, z, b, c, hold, m, y, stats, p, integrated)
    np.savez_compressed(
        OUT / "havenbomb-local.npz",
        r=z["r"],
        tick=z["tick"],
        carrier=c,
        **m,
        **stats,
        **integrated,
        hold_death=hold["death"],
        hold_plant=hold["plant"],
        start=z["start"],
        delay=b["delay"],
        **{"y_" + k: v for k, v in y.items()},
        **{"p_" + k: v for k, v in p["full"].items()},
    )


if __name__ == "__main__":
    main()
