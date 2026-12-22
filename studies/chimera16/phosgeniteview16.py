"""Phosgenite. After a CT wound, which quiet defenders will fire soon?

Development only. Revisit Aragonite View's 4,319 active preplant clocks
two seconds after a qualifying CT wound. Collapse duplicate clocks within
the round and include every live CT without a personal gunshot in the last
32 ticks, including the wounded player. Each person contributes one binary
risk of firing in the next second, independent of which teammate acts
first. First clocks keep all quiet defenders in the first eligible reading
per round. Do not condition on future shots, fights, plants or survival.

The friendly model sees own and shared CT poses, loadouts and recent fire,
public counts and kill information, and anonymous cue aggregates. Screen
is an estimated enemy in view now or 250 ms ago with scope, walls, smoke
and reported flash considered. Over half a second use four 125 ms
step and gun bins from Orpiment, with in-range same-channel teammate
emissions suppressing the signal. Estimated ranges are 1,100 and 2,000
units. Coarse bearings use 30 degree sectors. No enemy position, emitter
identity or visibility beyond the anonymous flag goes into the model.
Estimates do not establish perception, intent, communication or causality.

Primary strict personal firing Brier, recent step inputs against the same
baseline including friendly masking, enemy gun sectors, earlier steps and
friendly state. Pooled adds total recent CT step reports. Count adds own
recent step occupancy. Full adds direction and movement toward sectors.
Wrong reallocates report bundles among quiet CTs on each clock, preserving
their totals. Mirror reverses bearings at evaluation only, keeping every
occupancy and trained coefficient. Face uses the current angle to each
step but no change in alignment or velocity toward it. Stale uses prior
sectors and volumes shifted by half a second. Reblock moves step reports
as Wrong, then suppresses them again for nearby friendly steps. No
individual opponent is tracked. Screen and sound are estimates only.
Strict excludes both teams, event and map. Teams allows the same map.
Maps excludes just the map. Series intervals hold predictions fixed.

Death is by two seconds after refresh. Fit death directly and conditional
on firing in training. On held series integrate both possible states and
score joint fire and death probabilities. A fired player may die before
the horizon. Round endings truncate observations. Signed turn means a
net yaw change of at least 15 degrees at +0.5 s if alive in an ongoing
round, else zero. A separate regression tests signed turn prediction.
Safe means shooting and living through the two-second horizon. Compare
the joint estimate with a direct binary fit. For CT win, fit baseline,
full, and full conditional on the four combinations of fire and loss.
Average held conditional probabilities with their forecast probabilities,
then average over quiet CTs within each clock. Use every quiet player as
a training row. All secondary outcomes, thresholds and matched checks
are exploratory, including controls added after the first firing fits.
Clear excludes a sampled screen, recent HP loss or gun report. Clean
also excludes own and nearby teammate steps in that half second. Stable
requires heading within 10 degrees of the current angle 0.25 and 0.5 s
ago and Clear. For Side use the latest 60, 90 or 120 degree step sector
if the last step-bearing bin lies to either side. Hits count turns toward
that side, misses turns away. Score is their signed rate, base is the
preceding half-second's rate relative to the same sector. This contrast
is descriptive and can reflect selection on prior turns. Sector rows
split the latest step into front (within 45 degrees), side and back.
Paired contrasts use one mean difference per clock among quiet players
with a step estimate and others without. Minus_base subtracts the base
forecast first. Team and time are shared, physical proximity may differ.
Calls use the earliest threshold crossing per round, then highest score,
then lowest slot. Lead is median seconds to fire on hits, half counts
hits at least 0.5 s ahead. Repeated readings overlap. Offline review only.
"""

import numpy as np
import pandas as pd
from apatiteview16 import cosine, wrap
from aragonitescore16 import load as observed
from aragoniteview16 import AGE, OUT, PANELS, bootstrap, first, folds, friendly_steps, load, logistic, signals
from epidotecue16 import angle
from gapfresh16 import rotate
from perception16 import frame
from scipy.special import expit

OUTPUT = OUT / "phosgeniteview.csv"


def clocks(ds):
    _, g, b, _, fall = ds
    idx = g["ids"]
    ok = (g["age"] == 0) & (g["side"] == 1) & (g["tick"] + AGE < b["plant"][idx]) & (b["remaining"][idx] > AGE)
    assert ok.sum() == 4319
    r = g["r"][ok]
    tick = g["tick"][ok]
    key, k = np.unique(r * 10**7 + tick + AGE, return_index=True)
    q = dict(r=r[k], tick=tick[k], ids=idx[ok][k])
    z = observed()
    order = z["r"] * 10**7 + z["tick"]
    assert (np.diff(order) > 0).all()
    i = np.searchsorted(order, key)
    np.testing.assert_array_equal(order[i], key)
    live = z["live"][i, 5:]
    quiet = live & (z["activity"][i, 5:, 0] >= 32)
    q.update(
        valid=live,
        quiet=quiet,
        sec=z["sec"][i],
        kit=z["kit"][i, 5:],
        n_t=z["live"][i, :5].sum(1),
        last=z["activity"][i, 5:, 0],
        counter=z["counter"][i, 5:],
        near=np.exp(-z["dist"][i, 0, :, 5:].min(1) / 750),
    )
    np.testing.assert_array_equal(q["valid"], fall[q["r"], 5:] > (q["tick"] + AGE)[:, None])
    screen = []
    for j in (0, 1):
        x = z["x"][i, j]
        in_view = z["seen"][i, j] & frame(x, x[:, :, 10] > 0)[1] & (x[:, :, 14, None] <= 0)
        screen.append(in_view[:, 5:, :5].any(2))
    q["screen"] = np.stack(screen, 2)
    q["u"], q["slot"] = np.where(quiet)
    print("wounds, players, rounds", len(i), len(q["u"]), len(np.unique(q["r"][q["u"]])), flush=True)
    return q


def pose(b, q, t):
    pos = np.searchsorted(b["off"], t)
    assert b["off"][pos] == t
    return b["x"][q["ids"], pos, 5:].astype(float)


def inputs(ds, q):
    _, _, b, raw, _ = ds
    live = q["valid"]
    quiet = q["quiet"]
    n = len(live)
    u = q["u"]
    j = q["slot"]
    row = np.arange(n)[:, None]
    peer = rotate(np.c_[quiet, quiet])[:, :5]
    old, mid, now = [pose(b, q, t) for t in (96, 112, 128)]
    hit = pose(b, q, 0)
    last = q["last"]
    blocked, own = friendly_steps(b, raw, q)
    active, theta = signals(b, raw, q, 128, now[:, :, 3])
    before, old_theta = signals(b, raw, q, 96, old[:, :, 3])
    step = active[:, :, :4]
    prior = before[:, :, :4]
    gun = active[:, :, 4:]
    assert not (np.concatenate([step, prior], 2) & blocked).any()
    move = now[:, :, :2] - old[:, :, :2]
    speed = np.linalg.norm(move, axis=2) / 128
    recent = now[:, :, :2] - mid[:, :, :2]
    latest = np.linalg.norm(recent, axis=2) / 64
    turn = wrap(now[:, :, 3] - old[:, :, 3])
    delta = wrap(now[:, :, 3] - mid[:, :, 3])
    gap = now[:, None, :, :3] - now[:, :, None, :3]
    team = live[:, None] & ~np.eye(5, dtype=bool)
    close = np.exp(-np.linalg.norm(gap, axis=3) / 500) * team
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)

    def pack(*a):
        return np.stack(np.broadcast_arrays(*a), -1)[u, j].astype(float)

    def volume(x):
        return pack(x.any(2), x[:, :, :2].sum(2), x[:, :, 2:].sum(2))

    def sectors(on, bearing):
        arc = np.deg2rad(wrap(bearing - now[:, :, 3, None]))
        drift = cosine(bearing - angle(move)[:, :, None]) * speed[:, :, None]
        aligned = np.exp(4 * (np.cos(arc) - 1))
        prior = np.exp(4 * (cosine(bearing - old[:, :, 3, None]) - 1))
        return pack(*[(on * a).sum(2) for a in (np.sin(arc), np.cos(arc), aligned, aligned - prior, drift)])

    own_damage = (old[:, :, 5] - now[:, :, 5]) > 0
    screen = q["screen"]
    weapon = q["kit"][:, :, 12]
    hp = now[:, :, 5]
    common = pack(
        q["sec"][:, None],
        q["n_t"][:, None],
        live.sum(1)[:, None],
        quiet.sum(1)[:, None],
        hp,
        now[:, :, 7] / 5000,
        ready,
        now[:, :, 10] > 0,
        now[:, :, 14] > 0,
        weapon == 2,
        weapon == 4,
        weapon == 5,
        now[:, :, 9] > 0,
        q["near"],
        screen[:, :, 0],
        screen[:, :, 1],
        q["counter"],
        (hit[:, :, 5] - hp) / 100,
        own_damage,
        last <= 64,
        last <= 128,
        speed,
        latest,
        np.abs(turn),
        np.abs(delta),
        np.sin(np.deg2rad(turn)),
        np.sin(np.deg2rad(delta)),
        (close * ready[:, None]).sum(2),
        close.max(2),
        (close * (last[:, None] <= 32)).sum(2),
        (close * screen[:, None, :, 0]).sum(2),
    )
    core = np.c_[common, volume(own[:, :, :4]), volume(blocked[:, :, :4]), volume(gun), sectors(gun, theta[:, :, 4:])]
    base = np.c_[core, volume(prior)]
    total = np.broadcast_to((step & quiet[:, :, None]).sum(1)[:, None], step.shape)
    counts = np.c_[total[u, j, :2].sum(1), total[u, j, 2:].sum(1)]
    pooled = np.c_[base, counts]
    count = np.c_[pooled, volume(step)]
    full = np.c_[count, sectors(step, theta[:, :, :4])]
    mirror = np.c_[count, sectors(step, theta[:, :, :4] + 180)]
    # Move a relative sector together with the occupancy when swapping listeners.
    wrong_step = step[row, peer]
    wrong_theta = theta[row, peer, :4] + (now[:, :, 3] - now[row, peer, 3])[:, :, None]
    np.testing.assert_array_equal((wrong_step & quiet[:, :, None]).sum(1), (step & quiet[:, :, None]).sum(1))
    wrong = np.c_[pooled, volume(wrong_step), sectors(wrong_step, wrong_theta)]
    stop = wrong_step & ~blocked[:, :, :4]
    reblock = np.c_[pooled, volume(stop), sectors(stop, wrong_theta)]
    old_total = (prior & quiet[:, :, None]).sum(1)
    stale = np.c_[base, old_total[u, :2].sum(1), old_total[u, 2:].sum(1), sectors(prior, old_theta[:, :, :4])]
    face = full[:, :-2]
    # Separate pooled friendly resources for round prices. No private opponent HP.
    ct = live.sum(1)
    nt = q["n_t"]
    q["team"] = np.c_[
        ct,
        nt,
        ct - nt,
        (ct - nt) / (ct + nt),
        ct == 1,
        nt == 1,
        q["sec"],
        np.exp((q["sec"] - 115) / 20),
        (hp * live).sum(1) / 100,
        (now[:, :, 7] * live).sum(1) / 5000,
        (ready & live).sum(1),
        (q["kit"][:, :, 10] > 0).sum(1),
        (q["near"] * live).sum(1),
        (hp * live).sum(1) / 100 / ct,
    ]
    q.update(
        step=step.any(2)[u, j],
        prior=prior.any(2)[u, j],
        gun=gun.any(2)[u, j],
        avoid=~(blocked[:, :, :4].any(2) | own[:, :, :4].any(2))[u, j],
        clear=~(screen.any(2) | own_damage)[u, j],
        still=(np.maximum(abs(turn), abs(delta)) < 10)[u, j],
        theta=wrap(theta[u, j, step[u, j].argmax(1)] - now[u, j, 3]),
        past=turn[u, j],
    )
    return dict(
        base=base,
        pooled=pooled,
        count=count,
        wrong=wrong,
        full=full,
        mirror=mirror,
        face=face,
        stale=stale,
        reblock=reblock,
    )


def labels(ds, q):
    d, _, b, raw, fall = ds
    u = q["u"]
    j = q["slot"]
    r = q["r"][u]
    clock = q["tick"][u] + AGE
    end = b["remaining"][q["ids"][u]] - AGE
    shots = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 5)]
    events = np.sort((shots[:, 0] * 10 + shots[:, 2]) * 10**7 + shots[:, 1])
    key = (r * 10 + j + 5) * 10**7 + clock
    i = np.searchsorted(events, key + 1)
    assert (key - np.r_[-(10**12), events][i] >= 32).all()
    shot = np.r_[events, 10**13][i] - key
    death = fall[r, j + 5] - clock
    assert (death > 0).all()
    fire = (shot <= 64) & (shot <= end)
    loss = (death <= 128) & (death <= end)
    assert (shot[fire] <= death[fire]).all()
    now = pose(b, q, 128)[u, j]
    ahead = pose(b, q, 160)[u, j]
    angle = wrap(ahead[:, 3] - now[:, 3])
    turn = np.sign(angle) * (np.abs(angle) >= 15) * (end > 32) * (death > 32)
    q.update(shot=shot, death=death, end=end, turn=angle)
    return dict(fire=fire, loss=loss, turn=turn, win=~d.win.to_numpy()[r].astype(bool))


def estimate(x, y, group, cv, mirror=None):
    n = len(x)
    out = np.full((n, 5), np.nan)
    reflected = np.full_like(out, np.nan) if mirror is not None else None
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any()
        u = x[tr]
        scale = u.std(0).clip(0.05)
        center = u.mean(0)
        train = np.c_[np.ones(len(u)), ((u - center) / scale).clip(-5, 5)]
        # Conditional mortality increment given fire. Fit on training labels alone.
        shoot = y["fire"][tr]
        loss = y["loss"][tr]
        alpha = logistic(train, shoot, penalty=100)
        beta = logistic(train, loss, penalty=100)
        gamma = logistic(np.c_[train, 4 * shoot], loss, penalty=100)
        penalty = np.eye(train.shape[1]) * 300
        penalty[0, 0] = 0
        direction = np.linalg.solve(train.T @ train + penalty, train.T @ y["turn"][tr])
        for design, dest in ((x, out), (mirror, reflected)):
            if design is None:
                continue
            test = np.c_[np.ones(te.sum()), ((design[te] - center) / scale).clip(-5, 5)]
            p = expit(test @ alpha)
            conditional = test @ gamma[:-1]
            loss_if_silent = expit(conditional)
            loss_if_fire = expit(conditional + 4 * gamma[-1])
            dest[te] = np.c_[p, expit(test @ beta), loss_if_silent, loss_if_fire, test @ direction]
    result = {}
    for k, m in (("model", out), ("mirror", reflected)):
        if m is None:
            continue
        assert np.isfinite(m).all()
        trigger, direct, no, yes, turn = m.T
        split = np.c_[(1 - trigger) * (1 - no), (1 - trigger) * no, trigger * (1 - yes), trigger * yes]
        np.testing.assert_allclose(split.sum(1), 1)
        result[k] = dict(
            fire=trigger, loss=direct, turn=turn, stage=split[:, 1] + split[:, 3], joint=split, safe=split[:, 2]
        )
    return result


def fit(d, q, x, y):
    group, panels = folds(d, q["r"])
    result = {}
    for s in PANELS:
        preds = {}
        for k in ("full", "base", "count", "wrong", "pooled", "face", "stale", "reblock"):
            if k in ("pooled", "reblock", "stale") and s != "strict":
                continue
            comp = estimate(x[k], y, group[q["u"]], panels[s], x["mirror"] if k == "full" else None)
            preds[k] = comp["model"]
            if k == "full":
                preds["mirror"] = comp["mirror"]
            print(s, k, {a: round(((v - y[a]) ** 2).mean(), 7) for a, v in preds[k].items() if a in y}, flush=True)
        result[s] = preds
    return result


def round_prices(d, q, x, y, fits):
    u = q["u"]
    n = len(u)
    group, panels = folds(d, q["r"])
    options = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]) * 4.0
    side = y["win"].astype(bool)
    response = 2 * y["fire"].astype(int) + y["loss"]
    result = {}
    for s in PANELS:
        win = {k: np.full(n, np.nan) for k in ("base", "full", "branch")}
        safe = np.full(n, np.nan)
        for a, b in panels[s]:
            tr = a[group[u]]
            te = b[group[u]]
            for key in ("base", "full"):
                data = np.c_[x[key], q["team"][u]]
                mu = data[tr].mean(0)
                sd = data[tr].std(0).clip(0.05)
                r = np.c_[np.ones(n), ((data - mu) / sd).clip(-5, 5)]
                fit = logistic(r[tr], side[tr], penalty=230)
                win[key][te] = expit(r[te] @ fit)
            z = x["full"]
            v = np.c_[np.ones(n), ((z - z[tr].mean(0)) / z[tr].std(0).clip(0.05)).clip(-5, 5)]
            safe[te] = expit(v[te] @ logistic(v[tr], response[tr] == 2, penalty=100))
            conditional = logistic(np.c_[r[tr], options[response[tr]]], side[tr], penalty=230)
            values = expit((r[te] @ conditional[:-2])[:, None] + options @ conditional[-2:])
            probs = fits[s]["full"]["joint"][te]
            win["branch"][te] = (values * probs).sum(1)
        assert np.isfinite(safe).all() and all(np.isfinite(v).all() for v in win.values())
        fits[s]["safe_direct"] = {"safe": safe}
        count = np.bincount(u, minlength=len(q["r"]))
        result[s] = {k: np.bincount(u, p, minlength=len(count)) / count.clip(1) for k, p in win.items()}
    return result


def scopes(q):
    u = q["u"]
    r = q["r"][u]
    tick = q["tick"][u]
    all_ = np.ones(len(u), bool)
    early = first(r, tick, np.zeros(len(u)), all_)
    no_pressure = q["clear"] & ~q["gun"]
    unmasked = no_pressure & q["avoid"]
    return dict(
        all=all_,
        first=np.isin(u, u[early]),
        clear=no_pressure,
        clean=unmasked,
        step=q["step"],
        clean_step=unmasked & q["step"],
        multiple=q["quiet"].sum(1)[u] >= 2,
        fresh=q["step"] & ~q["prior"],
        stable_clean=q["still"] & unmasked & q["step"],
        stable=q["still"] & no_pressure & q["step"],
    )


def assess(d, q, y, fits, wins, rows):
    u = q["u"]
    r = q["r"][u]
    cases = np.eye(4)[2 * y["fire"].astype(int) + y["loss"]]
    truth = dict(fire=y["fire"], loss=y["loss"], stage=y["loss"], turn=y["turn"], safe=cases[:, 2], joint=cases)

    def compare(s, scope, task, head, ref, mask, cost, other, p, target, stat):
        rows.append(
            dict(
                kind="brier" if task != "turn" else "mse",
                split=s,
                scope=scope,
                target=task,
                model=head,
                ref=ref,
                n=mask.sum(),
                score=cost[mask].mean(),
                base=other[mask].mean(),
                pred=p[mask].mean() if p.ndim == 1 else np.nan,
                observed=target[mask].mean() if target.ndim == 1 else np.nan,
                **stat((other - cost)[mask]),
            )
        )

    for scope, mask in scopes(q).items():
        stat = bootstrap(d, r[mask])
        for s in PANELS:
            if scope not in ("all", "first") and s != "strict":
                continue
            for task, target in truth.items():
                if scope not in ("all", "first") and task not in ("fire", "turn", "loss"):
                    continue
                preds = {k: v[task] for k, v in fits[s].items() if task in v}
                if task == "stage":
                    preds["direct"] = fits[s]["full"]["loss"]
                costs = {k: ((p - target) ** 2).reshape(len(u), -1).sum(1) for k, p in preds.items()}
                for ref, c in costs.items():
                    if ref == "full":
                        continue
                    if scope not in ("all", "first", "clean", "step") and ref not in ("base", "count", "mirror"):
                        continue
                    compare(s, scope, task, "full", ref, mask, costs["full"], c, preds["full"], target, stat)
            if scope not in ("all", "first"):
                continue
            valid = np.isin(np.arange(len(q["r"])), u[mask])
            target = ~d.win.to_numpy()[q["r"]].astype(bool)
            ci = bootstrap(d, q["r"][valid])
            for h, k in [("full", "base"), ("branch", "full"), ("branch", "base")]:
                p = wins[s][h]
                compare(s, scope, "ct_win", h, k, valid, (p - target) ** 2, (wins[s][k] - target) ** 2, p, target, ci)


def paired(d, q, y, fits, rows):
    # Compare against other quiet defenders at the same reading. Each
    # clock gets one contrast. Different positions remain a confounder.
    u = q["u"]
    on = q["step"]
    masks = scopes(q)
    p = fits["strict"]["base"]
    for name in ("all", "clear", "clean"):
        valid = masks[name]
        a, b = on & valid, ~on & valid
        na, nb = [np.bincount(u[m], minlength=len(q["r"])) for m in (a, b)]
        ok = (na > 0) & (nb > 0)
        ci = bootstrap(d, q["r"][ok])
        for target in ("fire", "loss"):
            for method, val in (("observed", y[target]), ("minus_base", y[target] - p[target])):
                ca, cb = [np.bincount(u[m], val[m], minlength=len(ok))[ok] / ct[ok] for m, ct in ((a, na), (b, nb))]
                rows.append(
                    dict(
                        kind="paired",
                        scope=name,
                        split="strict",
                        target=target,
                        model=method,
                        n=ok.sum(),
                        score=ca.mean(),
                        base=cb.mean(),
                        **ci(ca - cb),
                    )
                )
    angle = q["theta"]
    side = np.sign(angle)
    off = (abs(angle) >= 45) & (abs(angle) <= 135) & on
    future = y["turn"] * side
    prior = (abs(q["past"]) >= 15) * np.sign(q["past"]) * side
    for name in ("all", "clear", "clean", "stable", "stable_clean"):
        keep = masks[name] & off
        ci = bootstrap(d, q["r"][u[keep]])
        rows.append(
            dict(
                kind="side",
                scope=name,
                split="strict",
                target="turn",
                model="observed",
                n=keep.sum(),
                hits=(future[keep] > 0).sum(),
                miss=(future[keep] < 0).sum(),
                score=future[keep].mean(),
                base=prior[keep].mean(),
                **ci((future - prior)[keep]),
            )
        )


def angles(d, q, y, fits, rows):
    masks = scopes(q)
    recent = abs(q["theta"])
    for name in ("all", "clean", "clear"):
        allow = masks[name]
        for side, subset in [
            ("none", ~q["step"]),
            ("front", q["step"] & (recent <= 45)),
            ("side", q["step"] & (recent > 45) & (recent < 135)),
            ("back", q["step"] & (recent >= 135)),
        ]:
            use = allow & subset
            if not use.any():
                continue
            for target in ("fire", "loss"):
                labels = y[target][use]
                p = fits["strict"]["full"][target][use]
                rows.append(
                    dict(
                        kind="sector",
                        scope=name,
                        split="strict",
                        target=target,
                        model=side,
                        n=len(labels),
                        hits=labels.sum(),
                        observed=labels.mean(),
                        pred=p.mean(),
                        base=fits["strict"]["base"][target][use].mean(),
                    )
                )


def alerts(d, q, y, fits, rows):
    u = q["u"]
    r = q["r"][u]
    tick = q["tick"][u] + AGE
    full = fits["strict"]["full"]
    for name in ("all", "clear", "clean_step"):
        allow = scopes(q)[name]
        for key in ("base", "count", "full"):
            p = fits["strict"][key]["fire"]
            for cut in (0.15, 0.25, 0.4, 0.6):
                ids = first(r, tick, p, allow & (p >= cut))
                if not len(ids):
                    continue
                ok = y["fire"][ids]
                ahead = q["shot"][ids][ok] / 64
                loss = y["loss"][ids]
                rows.append(
                    dict(
                        kind="call",
                        scope=name,
                        split="strict",
                        target="fire",
                        model=key,
                        cut=cut,
                        n=len(ids),
                        rounds=len(np.unique(r[allow])),
                        hits=ok.sum(),
                        miss=(~ok).sum(),
                        pred=p[ids].mean(),
                        observed=ok.mean(),
                        lead=np.median(ahead) if len(ahead) else np.nan,
                        half=(ahead >= 0.5).sum(),
                        deaths=loss.sum(),
                        safe=(ok & ~loss).sum(),
                        ct_won=y["win"][ids].sum(),
                    )
                )
                if key == "full" and cut == 0.25 and name in ("clear", "clean_step"):
                    for which in (ok & ~loss, ok & loss, ~ok):
                        for i in ids[which & q["step"][ids]][:3]:
                            rec = d.iloc[r[i]]
                            print(
                                name,
                                rec.pair,
                                rec["map"],
                                rec["round"],
                                int(tick[i]),
                                "CT",
                                int(q["slot"][i]) + 1,
                                "fire",
                                round(p[i], 3),
                                "base",
                                round(fits["strict"]["base"]["fire"][i], 3),
                                "stage",
                                round(full["stage"][i], 3),
                                "fired",
                                q["shot"][i] / 64 if y["fire"][i] else None,
                                "died",
                                q["death"][i] / 64 if y["loss"][i] else None,
                                "win",
                                int(y["win"][i]),
                                flush=True,
                            )
        f = full["fire"]
        for l, h in zip((0, 0.05, 0.1, 0.2, 0.3, 0.5), (0.05, 0.1, 0.2, 0.3, 0.5, 1.01), strict=True):
            ids = allow & (f >= l) & (f < h)
            if not ids.any():
                continue
            rows.append(
                dict(
                    kind="calibration",
                    scope=name,
                    split="strict",
                    target="fire",
                    model="full",
                    cut=l,
                    n=ids.sum(),
                    hits=y["fire"][ids].sum(),
                    pred=f[ids].mean(),
                    observed=y["fire"][ids].mean(),
                )
            )


def main():
    ds = load()
    d = ds[0]
    q = clocks(ds)
    x = inputs(ds, q)
    y = labels(ds, q)
    fits = fit(d, q, x, y)
    wins = round_prices(d, q, x, y, fits)
    rows = []
    assess(d, q, y, fits, wins, rows)
    paired(d, q, y, fits, rows)
    alerts(d, q, y, fits, rows)
    angles(d, q, y, fits, rows)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUTPUT, index=False, float_format="%.9f")
    print(
        tab.query(
            "scope=='all' and split=='strict' and target in ['fire','loss','turn','ct_win'] and kind in ['brier','mse']"
        )[["target", "ref", "score", "base", "gain", "low", "high"]].to_string(index=False)
    )


if __name__ == "__main__":
    main()
