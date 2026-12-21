"""Can the shooter's allies stop a potential trade? Development spectator study.

Observe a unique preplant gun injury after one second without opposing
gun damage to this victim. Freeze half a second later, still preplant
and in round. Shooter A and at least one of A's teammates J must live.
The victim V may already have died. Select one live teammate H of V
within 1600 units of A, by present alignment to A, range, apparent
readiness and static lines. One vote per injury. Hold H constant in
the controls. Later outcomes and repeated episodes may overlap.

Counter means J damages H by gun before H damages A and before A dies,
even if A also hits H. Drop means J shoots H dead before A's death
and survives that tick. Reply means H damages A before any J or A
damages H. Trade means H shoots A dead after A shot V dead, within
two seconds of V's death, surviving the tick. All four events must
occur within two seconds after the forecast and before round closure.
Deficit is more deaths on V's side over the next three seconds.
Win is V's side winning the round.

Watched means a live J has a static line to H, about 20.5 degrees
of aim error or less, positive ammo and no reload, without estimated
smoke or flash obstruction. Open checks H's line to A without requiring
alignment. These are replay estimates of opportunity. They do not
establish awareness or intent. Quiet excludes H firing or exchanging
gun damage with live opponents over the last second, including now.
Late requires at least one second of lead. Alarms use the first
threshold crossing per eligible round. Intervals resample series of
held predictions, without refitting inside bootstrap replicates.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from focalcover16 import estimate, norm
from gapfresh16 import rotate
from history16 import OUT, development
from refugegrid16 import read
from rippleaway16 import sight
from tidehelp16 import pressure


def sample(d):
    z = read()
    w = {k: p for p, k in enumerate(z["off"])}
    x = z["x"][:, [w[i] for i in [-32, 0, 8, 16, 24, 32]]]
    live = x[:, -1, :, 5] > 0
    q = np.arange(len(live))
    a = z["i"]
    v = z["j"]
    ours = np.arange(10) // 5 == v[:, None] // 5
    guards = live & ~ours & (np.arange(10) != a[:, None])
    dist = norm(x[:, -1, :, :3] - x[q, -1, a, None, :3])
    helpers = live & ours & (np.arange(10) != v[:, None]) & (dist <= 1600)
    active = (z["tick"] + 32 < z["plant"]) & (z["remaining"] >= 32) & live[q, a] & helpers.any(1) & guards.any(1)
    active &= ~(live[:, None, :] & (x[:, :, :, 5] <= 0)).any((1, 2))
    active &= z["x"][q, w[-1], v, 5] > 0
    result = {key: z[key][active] for key in ("r", "tick", "i", "j", "dmg", "start", "remaining")}
    result["mark"] = z["x"][q, w[-1], v, :3][active]
    result["tick"] += 32
    result.update(x=x[active], live=live[active], ours=ours[active], guard=guards[active], helper=helpers[active])
    result.update(sight(d, result))
    return result


def flash(z):
    x = z["x"]
    return np.logical_or.reduce(
        [(x[:, -1, :, 14] != x[:, i, :, 14]) & (x[:, -1, :, 14] > t / 64) for i, t in enumerate([64, 32, 24, 16, 8])]
    )


def choose(z):
    x = z["x"][:, -1]
    i = z["i"]
    u = np.arange(len(x))
    theta = degrees(x)[u, :, i]
    clear = z["wall"][:, 1] & ~z["screen"][:, 1]
    live_ray = clear[u, :, i] & ~flash(z)
    dist = norm(x[:, :, :3] - x[u, i, None, :3])
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    score = np.exp(-dist / 850 - theta / 50) * (0.4 + 0.6 * ready) * (0.35 + 0.65 * live_ray)
    k = np.where(z["helper"], score, -1).argmax(1)
    assert z["helper"][u, k].all()
    return k


def outcomes(d, z, k):
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(k)
    u = np.arange(n)
    a = z["i"]
    v = z["j"]
    time = np.full((n, 10), 999)
    killer = np.full((n, 10), -1, int)
    hit = np.full((n, 10, 10), 999)
    prior = np.zeros((n, 10, 10), bool)
    shot = np.zeros((n, 10, 2), bool)
    step = np.zeros((n, 10), bool)
    for q, (row, now) in enumerate(zip(z["r"], z["tick"], strict=True)):
        left, right = np.searchsorted(log[:, 0], [row, row + 1])
        _, t, i, j, gun, kind, amount = log[left:right].T
        dt = t - now
        known = (dt >= -64) & (dt <= 0)
        use = known & (kind == 2) & (gun == 1) & (i >= 0)
        shot[q, i[use], (dt[use] >= -32).astype(int)] = True
        step[q, i[known & (kind == 3) & (i >= 0)]] = True
        hurt = (kind == 0) & (gun == 1) & (amount > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        m = known & hurt
        prior[q, i[m], j[m]] = True
        m = (dt > 0) & (dt <= 128) & hurt
        np.minimum.at(hit[q], (i[m], j[m]), dt[m])
        m = (dt >= -32) & (dt <= 192) & (kind == 1) & (j >= 0)
        assert len(np.unique(j[m])) == m.sum()
        time[q, j[m]] = dt[m]
        killer[q, j[m]] = np.where(gun[m] > 0, i[m], -1)
    ta, tv, tk = time[u, a], time[u, v], time[u, k]
    assert (ta > 0).all() and (tk > 0).all()
    np.testing.assert_array_equal(tv > 0, z["live"][u, v])
    guard = z["guard"]
    interception = np.where(guard, hit[u, :, k], 999).min(1)
    attack = hit[u, k, a]
    kill = killer[u, k]
    drop = (tk < ta) & (tk <= 128) & (kill >= 0) & guard[u, kill] & (time[u, kill] > tk)
    counter = (interception < attack) & (interception < ta)
    reply = (attack < interception) & (attack < hit[u, a, k])
    death = (time > 0) & (time <= 192)
    deficit = (death * np.where(z["ours"], 1, -1)).sum(1) > 0
    frag = (killer[u, a] == k) & (ta <= 128) & (tk > ta)
    trade = frag & (killer[u, v] == a) & (ta > tv) & (ta - tv <= 128)
    win = d.win.to_numpy()[z["r"]] == (v < 5)
    truth = dict(counter=counter, drop=drop, reply=reply, trade=trade, deficit=deficit, win=win)
    extra = dict(
        late=counter & (interception >= 64),
        late_trade=trade & (ta >= 64),
        frag=frag,
        anyloss=tk <= 128,
        shooter_loss=ta <= 128,
    )
    repeat = (guard & (prior[u, :, k] | prior[u, k, :])).any(1)
    quiet = ~(repeat | shot[u, k].any(1) | prior[u, a, k] | prior[u, k, a])
    masks = dict(
        all=k >= 0,
        quiet=quiet,
        repeat=repeat,
        fresh_pair=~repeat,
        still_alive=tv > 0,
        loss=(tv <= 0) & (killer[u, v] == a),
        several=guard.sum(1) >= 2,
        multiple=z["helper"].sum(1) >= 2,
    )
    past = dict(shot=shot, step=step, hurt=prior)
    print(n, {k: v.sum() for k, v in truth.items()}, {k: v.sum() for k, v in masks.items()}, flush=True)
    return truth, extra, masks, past, hit[u, :, k], kill, interception, ta, tv, tk, attack


def design(d, z, k, masks, past):
    u = np.arange(len(k))
    a, v = z["i"], z["j"]
    x = z["x"][:, -1]
    old = z["x"][:, 1]
    loc = x[:, :, :3]
    origin = old[:, :, :3]
    live = z["live"]
    ours = z["ours"]
    guard = z["guard"]
    h = z["helper"]
    shot = past["shot"][:, :, 1]
    step = past["step"]
    hurt = past["hurt"]

    def pair(v):
        return np.c_[(v * live * ours).sum(1), (v * live * ~ours).sum(1)]

    def top(mask, v):
        return (mask * v).max(1)

    def dist(loc):
        return norm(loc[:, :, None] - loc[:, None])

    def angle(x):
        return np.exp(-degrees(x) / 18)

    proximity = np.exp(-dist(loc) / 900)
    align = angle(x)
    prior = angle(old)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    blind = flash(z)
    walls = z["wall"][:, 1]
    screen = z["screen"][:, 1]
    ray = walls & ~screen & ~blind[:, :, None]
    risk = proximity * (0.08 + 0.92 * align) * ray * (0.25 + 0.75 * ready[:, :, None])
    count = pair(live)
    clock = (z["tick"] - z["start"]) / 64
    site = pressure(d, z["r"], x)
    state = np.c_[
        v < 5,
        clock,
        np.exp((clock - 115) / 20),
        count,
        count == 1,
        (count[:, 0] - count[:, 1]) * 5 / count.sum(1),
        pair(x[:, :, 5]),
        pair(x[:, :, 7]),
        pair(ready),
        pair(shot),
        pair(blind),
        site,
        site[:, [0, 2, 6]] * (v[:, None] < 5),
    ]
    focal = [
        live[u, v],
        x[u, v, 5],
        masks["loss"],
        z["dmg"],
        norm(loc[u, k] - z["mark"]),
        norm(loc[u, a] - z["mark"]),
        hurt[u, k, a],
        hurt[u, a, k],
        shot[u, k],
        shot[u, a],
        step[u, a],
        step[u, k],
        masks["repeat"],
        h.sum(1),
    ]
    for i, j in [(k, a), (a, k)]:
        focal.extend(
            [
                x[u, i, 5],
                x[u, i, 7],
                ready[u, i],
                blind[u, i],
                norm(loc[u, i] - origin[u, i]),
                align[u, i, j],
                prior[u, i, j],
                ray[u, i, j],
                risk[u, i, j],
            ]
        )
    focal.extend([screen[u, k, a], proximity[u, k, a], top(h, risk[u, :, a]), top(h, risk[u, a, :])])
    direct = np.c_[state, np.column_stack(focal)]
    gp = proximity[u, :, k]
    approach = gp - np.exp(-norm(origin - origin[u, k, None]) / 900)
    contact = guard[:, :, None] & h[:, None, :]

    def peak(v):
        return (v * contact).max((1, 2))

    geo = np.c_[
        top(guard, gp),
        (guard * gp).sum(1),
        top(guard, proximity[u, :, a]),
        top(guard, approach),
        top(guard, gp * shot),
        top(guard, gp * step),
        top(guard, gp * ready),
        top(guard, gp * blind),
    ]
    nearby = np.c_[direct, geo]
    field = np.c_[
        nearby,
        peak(risk),
        peak(risk.transpose(0, 2, 1)),
        peak(align),
        peak(align.transpose(0, 2, 1)),
        (contact & ray).sum((1, 2)),
        (contact & screen).sum((1, 2)),
        (contact * proximity).sum((1, 2)),
    ]

    def cover(receiver, alignment, near, visible, gear):
        towards = alignment[u, :, receiver]
        back = alignment[u, receiver, :]
        line = visible[u, :, receiver]
        returned = visible[u, receiver, :]
        local = near[u, :, receiver]
        threat = local * (0.08 + 0.92 * towards) * line * (0.25 + 0.75 * gear)
        answer = local * (0.08 + 0.92 * back) * returned
        return np.column_stack(
            [
                top(guard, w)
                for w in [
                    towards,
                    back,
                    line,
                    returned,
                    line * towards,
                    returned * back,
                    threat,
                    answer,
                    threat * (1 - back),
                    threat * shot,
                    threat * (~returned),
                    threat * align[u, k, a][:, None],
                ]
            ]
            + [(threat * guard).sum(1)]
        )

    peer = rotate(h)[u, k]
    fake = x.copy()
    fake[:, :, 3:5] = x[u[:, None], rotate(guard), 3:5]
    old_ready = (old[:, :, 8] > 0) & (old[:, :, 9] == 0)
    old_ray = (
        z["wall"][:, 0]
        & ~z["screen"][:, 0]
        & ~((old[:, :, 14] > 0.5) & (z["x"][:, 0, :, 14] != old[:, :, 14]))[:, :, None]
    )
    true = cover(k, align, proximity, ray, ready)
    models = dict(
        direct=direct,
        nearby=nearby,
        field=field,
        linked=np.c_[field, true],
        wrong=np.c_[field, cover(peer, align, proximity, ray, ready)],
        rotate=np.c_[field, cover(k, angle(fake), proximity, ray, ready)],
        stale=np.c_[field, cover(k, prior, np.exp(-dist(origin) / 900), old_ray, old_ready)],
        dry=np.c_[field, cover(k, align, proximity, walls, ready)],
    )
    aligned = guard & ray[u, :, k] & (align[u, :, k] > 0.32) & ready
    was = guard & old_ray[u, :, k] & (prior[u, :, k] > 0.32) & old_ready
    masks["watched"] = aligned.any(1)
    masks["fresh"] = aligned.any(1) & ~was.any(1)
    masks["unseen"] = aligned.any(1) & ~(aligned & ray[u, k, :]).any(1)
    masks["unwatched"] = ~aligned.any(1)
    masks["smoke_flash"] = (guard & (screen[u, :, k] | blind)).any(1)
    masks["unknown"] = ~(guard & ray[u, :, k]).any(1)
    masks["open"] = ray[u, k, a]
    masks["quiet_open"] = masks["quiet"] & ray[u, k, a]
    masks["open_watched"] = ray[u, k, a] & aligned.any(1)
    masks["open_free"] = ray[u, k, a] & ~aligned.any(1)
    masks["fresh_watch"] = aligned.any(1) & ~masks["repeat"]
    masks["clean_watch"] = aligned.any(1) & masks["quiet"]
    masks["clean_open_watch"] = aligned.any(1) & masks["quiet_open"]
    masks["clean_open_free"] = ~aligned.any(1) & masks["quiet_open"]
    return models, aligned, ray, proximity, align, ready, blind, screen


def project(d, z, k, models, masks, ray, proximity, align, ready, blind, screen):
    from pathlib import Path

    from focalcover16 import cast
    from sight16 import TriangleMesh, clear, rtcore_scene
    from startcover16 import clouds, obscured

    u = np.arange(len(k))
    guard = z["guard"]
    a = z["i"]
    current = z["x"][:, -1]
    velocity = current[:, :, :3] - z["x"][:, -2, :, :3]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] - z["start"]) / 64
    bank = clouds(frame)
    trials = {"forward": 1, "reverse": -1}
    record = {name: np.zeros((len(k), 10, 3)) for name in trials}
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        i, j = np.where(guard[idx])
        q = idx[i]

        def eye(p):
            p0 = p[:, :3].copy()
            p0[:, 2] += 64 - 18 * p[:, 11]
            return p0

        def advance(p, shift, scene=scene):
            start = eye(p)
            valid = norm(shift) > 0
            valid[valid] = clear(scene, start[valid], (start + shift)[valid])
            move = p.copy()
            move[:, :3] += shift * valid[:, None]
            return move

        for direction, sign in trials.items():
            for col, scale in enumerate([2, 4, 7]):
                w = scale * sign
                src = advance(current[q, j], w * velocity[q, j])
                end = advance(current[q, k[q]], w * velocity[q, k[q]])
                body = end[:, :3].copy()
                body[:, 2] += 45 - 14 * end[:, 11]
                clearline = cast(scene, src, end).mean(1)
                blocked = obscured(bank, q, eye(src), body)
                record[direction][q, j, col] = clearline * ~blocked * ~blind[q, j]
        del advance, mesh, scene, tri
    on = ray[u, :, k] & guard
    masks["potential"] = ~on.any(1) & record["forward"].any((1, 2))
    angle = align[u, :, k]
    near = proximity[u, :, k]
    for name, p in record.items():
        maxline = p.max(2)
        bearing = near * (0.1 + angle) * (0.25 + 0.75 * ready)
        press = maxline * bearing
        models[name] = np.c_[
            models["linked"],
            p.max(1),
            press.max(1),
            press.sum(1),
            (press * ~on).max(1),
            press.max(1) * align[u, k, a],
            (maxline * near).max(1),
        ]
    return models


def integrate(d, r, forms, truth, pred):
    from exactbridge16 import partners
    from tidehelp16 import fit_heads

    y = np.c_[truth["deficit"], truth["win"]].astype(float)
    assert not (truth["trade"] & truth["drop"]).any()
    outcome = np.eye(3)[truth["drop"].astype(int) + 2 * truth["trade"].astype(int)]
    surface = np.full((len(r), 3, 2), np.nan)
    for a, b in partners(d, r, 0, "both", True):
        surface[b] = fit_heads(forms["field"], a, b, y, outcome, True)
    assert np.isfinite(surface).all()
    for key in ("field", "linked", "forward", "wrong", "stale"):
        v = pred[key]
        mass = np.c_[np.maximum(0, 1 - v["drop"] - v["trade"]), v["drop"], v["trade"]]
        mass /= mass.sum(1, keepdims=True)
        value = (surface * mass[:, :, None]).sum(1)
        pred["mix_" + key] = dict(deficit=value[:, 0], win=value[:, 1])
    return pred


def report(d, z, truth, extra, masks, pred):
    from leanwarn16 import first

    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    rows = []

    def counts(scope, m, **kwargs):
        rows.append(
            dict(
                section="counts",
                scope=scope,
                n=m.sum(),
                rounds=np.unique(r[m]).size,
                series=frame.series[m].nunique(),
                **{k: y[m].sum() for k, y in {**truth, **extra}.items()},
                **kwargs,
            )
        )

    for name, m in masks.items():
        counts(name, m)
    for scope in ("all", "multiple", "several", "quiet", "first", "open", "smoke_flash", "unknown"):
        m = masks[scope]
        w = np.full(m.sum(), 1 / m.sum())
        for key, y in truth.items():
            if scope not in ("all", "first", "quiet") and key not in ("counter", "drop", "trade"):
                continue
            tests = [
                ("direct", "forward"),
                ("field", "forward"),
                ("direct", "linked"),
                ("field", "linked"),
                ("wrong", "linked"),
                ("stale", "linked"),
                ("rotate", "linked"),
                ("dry", "linked"),
                ("nearby", "field"),
                ("linked", "forward"),
                ("reverse", "forward"),
            ]
            if key in ("win", "deficit"):
                tests.extend(
                    [
                        ("field", "mix_forward"),
                        ("mix_field", "mix_forward"),
                        ("mix_wrong", "mix_forward"),
                        ("direct", "mix_forward"),
                    ]
                )
            for ref, model in tests:
                if scope != "all" and ref not in ("field", "wrong", "linked", "mix_field"):
                    continue
                p = pred[model][key][m]
                old = (pred[ref][key][m] - y[m]) ** 2
                err = (p - y[m]) ** 2
                delta = old - err
                ci = compare(frame[m], delta, w)
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        outcome=key,
                        n=m.sum(),
                        ref=ref,
                        model=model,
                        observed=y[m].mean(),
                        forecast=p.mean(),
                        base=old.mean(),
                        brier=err.mean(),
                        gain=delta.mean(),
                        **ci,
                    )
                )
    for scope in (
        "watched",
        "fresh",
        "clean_watch",
        "open_watched",
        "open_free",
        "clean_open_watch",
        "clean_open_free",
        "potential",
    ):
        m = masks[scope]
        if m.sum() < 25:
            continue
        for model in ("field", "linked", "forward"):
            for key, y in truth.items():
                p = pred[model][key][m]
                ci = compare(frame[m], y[m] - p, np.full(m.sum(), 1 / m.sum()))
                rows.append(
                    dict(
                        section="group",
                        scope=scope,
                        outcome=key,
                        n=m.sum(),
                        model=model,
                        observed=y[m].mean(),
                        forecast=p.mean(),
                        **ci,
                    )
                )
    for name in ("counter", "drop", "trade"):
        for model in ("field", "linked", "forward", "wrong"):
            p = pred[model][name]
            for cutoff in (0.2, 0.4):
                idx = first(p >= cutoff, r, z["tick"])
                m = np.zeros(len(r), bool)
                m[idx] = True
                if m.sum() < 25:
                    continue
                ci = compare(frame[m], truth[name][m] - p[m], np.full(m.sum(), 1 / m.sum()))
                counts(
                    "alarm",
                    m,
                    outcome=name,
                    model=model,
                    cutoff=cutoff,
                    coverage=m.sum() / len(set(r)),
                    forecast=p[m].mean(),
                    observed=truth[name][m].mean(),
                    misses=(~truth[name][m]).sum(),
                    bias_low=ci["series_low"],
                    bias_high=ci["series_high"],
                )
                if name == "counter" and model == "forward" and cutoff == 0.4:
                    for flag in (True, False):
                        use = idx[truth[name][idx] == flag]
                        if len(use):
                            j = use[np.argmin(abs(p[use] - p[idx].mean()))]
                            print(
                                "example",
                                frame.iloc[j].to_dict(),
                                (z["tick"][j] - z["start"][j]) / 64,
                                z["i"][j],
                                z["j"][j],
                                z["chosen"][j],
                                p[j],
                                flag,
                            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "reefhelp.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "all") & table.ref.isin(["field", "linked", "mix_field"]),
            ["outcome", "ref", "model", "gain", "series_low", "series_high"],
        ].to_string(index=False)
    )


def main():
    from leanwarn16 import first

    d = development()[0]
    z = sample(d)
    k = choose(z)
    z["chosen"] = k
    truth, extra, masks, past, hits, kill, interception, ta, tv, tk, attack = outcomes(d, z, k)
    forms, aligned, *geometry = design(d, z, k, masks, past)
    u = np.arange(len(k))
    extra["watch_hit"] = truth["counter"] & (np.where(aligned, hits, 999).min(1) == interception)
    extra["watch_kill"] = truth["drop"] & aligned[u, kill]
    masks["first"] = np.zeros(len(k), bool)
    masks["first"][first(k >= 0, z["r"], z["tick"])] = True
    forms = project(d, z, k, forms, masks, *geometry)
    pred = estimate(d, z["r"], forms, truth)
    integrate(d, z["r"], forms, truth, pred)
    np.savez_compressed(
        OUT / "reefhelp-local.npz",
        **{key: z[key] for key in ("r", "tick", "i", "j", "chosen", "guard", "start")},
        **{key: pred[key]["counter"] for key in ("direct", "field", "linked", "forward")},
        **truth,
        hit=hits,
        aligned=aligned,
        interception=interception,
        attack=attack,
        ta=ta,
        tv=tv,
        tk=tk,
        kill=kill,
    )
    report(d, z, truth, extra, masks, pred)


if __name__ == "__main__":
    main()
