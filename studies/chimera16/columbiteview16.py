"""Columbite. After nearby friendly gunfire, can I respond before falling?

Development, offline replay only. Use the distinct active preplant
Aragonite wound clocks at zero, one and two seconds. These are
spectator-timed readings, not a model of detecting wounds. At each,
keep living players silent for 32 ticks with a living teammate within
750 units who shot in the last 16 ticks. Use the nearest such shooter,
then the lowest slot. No future filter and no wound side, victim
identity or hidden opponent position in the inputs. Opposing gun
events and trades serve as labels. Horizon ends at round end if earlier.

Primary summed Brier on fire within one second, death without a shot
by then, or neither. Same-tick gunfire counts as fire. Compare Full
against Basic with the same shared friendly states and anonymous
screen and sound estimates. Full adds probes at eight fixed distances
along the teammate's current gaze, checking static walls and smoke
from both players and the potential responder's alignment. Project
that player's quarter-second horizontal move for another half second,
capped at 128 units and stopped before a wall. No projectile or target
is reconstructed. Back reverses this projection, Static omits it, Prior
borrows the shooter's aim half a second ago and Borrow takes another
living teammate's aim if possible. Own drops shooter sight and sound
from Basic. Mute, Blind and Rotated respectively omit sound, omit
screen estimates, and reassign the shooter's screen and sound to another
teammate where possible in Full. Anonymous sound follows Orpiment's
30-degree bins, masking in-range friendly activity in the channel and bin.
Screen uses sampled walls, smoke, pose, scope and reported flash. Actual
communication, hearing, perception, intent and causality are unknown.

Train pooled ridge logistic models with fold-specific scales, Tantalite
16-step fits plus rare-event Newton refresh. Renormalize the direct race
when the two probabilities sum above one. Stage predicts any early
event, then death given an event. Combine fire with survival or damage
after firing through two seconds. Model loss by two seconds given fire,
given neither event, or guaranteed if stopped. For win, integrate five
states over early event and loss, then average within each clock and
side. Stage trade predicts shooter death, then the quiet player killing
their gun killer strictly later within 96 ticks, all by two seconds.
No actual future is used in held predictions. First keeps all eligible
pairs on the first qualifying clock per round. Late excludes impact.
Hidden means no sampled responder screen. Calls keep first crossing per
round, then highest score, then row order. Lead in seconds on hits,
examples print shooter then potential responder, tick offsets at 64 Hz.
Strict excludes both teams, event and map. Teams permits map. Maps
excludes only map. Series bootstrap holds predictions fixed. Repeated
readings overlap. All secondary tests exploratory.
"""

import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from aragonitebank16 import read, window
from epidotecue16 import eye
from gapfresh16 import rotate
from phosgeniteview16 import cosine, frame, signals, wrap
from sight16 import TriangleMesh, clear, rtcore_scene
from smithsoniteview16 import OUT, bootstrap, dot, first, folds, load, norm, unit
from startcover16 import clouds, obscured
from tantaliteview16 import expit, logistic, logits

FILE = OUT / "columbiteview.csv"


def cohort(z):
    key = 10**7 * z["r"] + z["tick"]
    _, ix = np.unique(key, return_index=True)
    live = z["live"][ix]
    recent = z["activity"][ix, :, 0]
    views = live & (recent < 16)
    quiet = live & (recent >= 32)
    a, i = np.where(quiet)
    coords = z["x"][ix, 0, :, :3]
    delta = coords[a] - coords[a, i, None]
    gap = norm(delta)
    choices = views[a] & (i[:, None] // 5 == np.arange(10) // 5)
    gap[~choices] = np.inf
    nearby = gap.min(1) <= 750
    a, i, j = a[nearby], i[nearby], gap.argmin(1)[nearby]
    own = np.arange(10) // 5 == i[:, None] // 5
    other = live[a] & own & (np.arange(10) != i[:, None])
    wrong = rotate(other)[np.arange(len(a)), j]
    assert (i != j).all() and (wrong != i).all() and live[a, wrong].all()
    assert (wrong // 5 == i // 5).all()
    source = ix[a]
    t = dict(
        r=z["r"][source],
        tick=z["tick"][source],
        age=z["age"][source],
        side=i // 5,
        i=i,
        j=j,
        k=wrong,
        u=source,
        recent=recent[a, j],
        dist=gap[nearby].min(1),
        n=choices[nearby].sum(1),
    )
    return t


def targets(ds, t):
    d, _, _, raw, fall = ds
    r, now, who, mate = t["r"], t["tick"], t["i"], t["j"]
    n = len(r)
    a, e = window(raw, r, now, 128)
    _, tick, src, dst, gun, kind, hp = e.T
    lag = tick - now[a]

    def time_to(test):
        out = np.full(n, 999)
        np.minimum.at(out, a[test], lag[test])
        return out

    shot = (kind == 2) & (src >= 0) & (gun == 1)
    harm = (kind == 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (hp > 0)
    action = time_to(shot & (src == who[a]))
    again = time_to(shot & (src == mate[a]))
    loss = fall[r, who] - now
    peer_loss = fall[r, mate] - now
    assert ((action <= loss) | (action == 999)).all()
    assert (loss > 0).all() and (peer_loss > 0).all()
    deal = time_to(harm & (src == who[a]) & (lag >= action[a]))
    wound = time_to(harm & (dst == who[a]))
    dd = raw
    gun_death = (dd[:, 5] == 1) & (dd[:, 4] == 1) & (dd[:, 2] >= 0) & (dd[:, 3] >= 0) & (dd[:, 2] // 5 != dd[:, 3] // 5)
    rr, _, killer, fallen = dd[gun_death, :4].T
    by = np.full_like(fall, -1)
    by[rr, fallen] = killer
    threat = by[r, mate]
    revenge = fall[r, threat] - now
    trade = (
        (threat >= 0) & (by[r, threat] == who) & (revenge > peer_loss) & (revenge <= peer_loss + 96) & (revenge <= 128)
    )
    fire = action <= 64
    stopped = ~fire & (loss <= 64)
    duel = wound <= 128
    safe = fire & (loss > 128)
    t.update(action=action, again=again, loss=loss, peer_loss=peer_loss, deal=deal, wound=wound, revenge=revenge)
    y = dict(
        fire=fire,
        stopped=stopped,
        event=fire | stopped,
        duel=duel,
        safe=safe,
        damage=fire & (deal <= 128),
        loss=loss <= 128,
        trade=trade,
        peer_loss=peer_loss <= 128,
        both_loss=(loss <= 128) & (peer_loss <= 128),
        win=d.win.to_numpy()[r] != t["side"],
    )
    print("pairs", n, "clocks", len(np.unique(t["u"])), "rounds", len(np.unique(r)))
    for k, sel in dict(all=r >= 0, ct=who >= 5, t=who < 5).items():
        print(k, int(sel.sum()), {key: int(v[sel].sum()) for key, v in y.items()})
    return y


def ray(x):
    yaw, pitch = np.deg2rad(x[..., 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def probe(d, t, z):
    f = d.iloc[t["r"]].reset_index(drop=True)
    u, i, j, k = t["u"], t["i"], t["j"], t["k"]
    f["seconds"] = z["sec"][u]
    cloud = clouds(f)
    actor = z["x"][u, 0, i].astype(float)
    former = z["x"][u, 1, i].astype(float)
    origin = eye(actor)
    facing = ray(actor)
    shooter = eye(z["x"][u, 0, j]).astype(float)
    travel = 2 * (origin - eye(former))
    travel[:, 2] = 0
    travel *= 128 / norm(travel).clip(128)[:, None]
    heading = ray(z["x"][u, 0, j])
    directions = dict(ray=heading, prior=ray(z["x"][u, 2, j]), borrow=ray(z["x"][u, 0, k]))
    spans = np.array([96, 192, 320, 480, 640, 896, 1280, 1800])
    out = {}
    for name, ix in f.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)

        def projected(step, ix=ix, scene=scene):
            a = origin[ix]
            reach = scene.run(
                np.ascontiguousarray(a, dtype="f"), np.ascontiguousarray(step, dtype="f"), query="DISTANCE"
            )
            fraction = np.where(norm(step) > 0, (reach - 12 / norm(step).clip(1)).clip(0, 1), 0)
            return a + step * fraction[:, None]

        a = origin[ix]
        ahead = projected(travel[ix])
        reverse = projected(-travel[ix])
        starter = shooter[ix]
        watch = clear(scene, a, starter) & ~obscured(cloud, ix, a, starter)
        unique = np.repeat(ix, len(spans))
        for key, aim in directions.items():
            head = aim[ix]
            points = starter[:, None, :] + head[:, None, :] * spans[None, :, None]
            ends = points.reshape(-1, 3)

            def lanes(pos, scene=scene, unique=unique, ends=ends):
                begins = np.repeat(pos, len(spans), axis=0)
                ok = clear(scene, begins, ends) & ~obscured(cloud, unique, begins, ends)
                return ok.reshape(len(pos), -1)

            lead = lanes(starter)
            valid = lanes(a)

            def shared(pos, both, ix=ix, points=points):
                target = unit(points - pos[:, None, :])
                dotprod = dot(target, facing[ix, None, :])
                ready = dotprod > 0.70
                return np.c_[
                    both.mean(1),
                    both[:, :4].mean(1),
                    (ready & both).mean(1),
                    (np.exp(5 * (dotprod - 1)) * both).max(1),
                    (np.exp(40 * (dotprod - 1)) * both).max(1),
                    (np.exp(-norm(points - pos[:, None]) / 500) * both).max(1),
                ]

            fixed = np.c_[watch, lead.mean(1), lead[:, :4].mean(1), valid.mean(1), shared(a, lead & valid)]

            def put(label, values, ix=ix):
                out.setdefault(label, np.zeros((len(i), values.shape[1])))[ix] = values

            for alternative, loc in (
                [(key, ahead), ("back", reverse), ("static", a)] if key == "ray" else [(key, ahead)]
            ):
                projected_lines = lanes(loc) & lead
                stats = shared(loc, projected_lines)
                put(
                    alternative,
                    np.c_[fixed, stats, (projected_lines & ~valid).mean(1), (lead & valid & ~projected_lines).mean(1)]
                    if alternative != "static"
                    else fixed,
                )
        del mesh, scene, tri
    return out


def audio(b, raw, z, t):
    u = t["u"]
    n = len(u)
    heard = np.zeros((n, 5, 8), bool)
    angles = np.zeros((n, 5, 8))
    for side in (0, 1):
        bank = {**b, "j": np.full(len(b["j"]), side * 5)}
        for age in (0, 64, 128):
            row = np.flatnonzero((t["side"] == side) & (t["age"] == age))
            key, ix = np.unique(u[row], return_inverse=True)
            seg = slice(side * 5, side * 5 + 5)
            q = dict(ids=z["ix"][key], valid=z["live"][key, seg])
            sound, yaw = signals(bank, raw, q, age, z["x"][key, 0, seg, 3])
            heard[row], angles[row] = sound[ix], yaw[ix]
    return heard, angles


def inputs(ds, z, t):
    d, _, b, raw, _ = ds
    u, i, j, k = t["u"], t["i"], t["j"], t["k"]
    shot = t["recent"]
    live = z["live"][u]
    team = (np.arange(10) // 5 == t["side"][:, None]) & live
    friend = team.sum(1)
    enemy = live.sum(1) - friend
    current = z["x"][u, 0]
    previous = z["x"][u, 2]
    ready = (current[:, :, 8] > 0) & (current[:, :, 9] == 0) & (current[:, :, 14] <= 0)
    sec = z["sec"][u]
    team_state = np.c_[
        friend,
        enemy,
        friend - enemy,
        (friend - enemy) / (friend + enemy),
        t["side"],
        t["n"],
        sec,
        np.exp((sec - 115) / 20),
        (team * current[:, :, 5]).sum(1) / 100,
        (team * current[:, :, 7]).sum(1) / 5000,
        (team & ready).sum(1),
        shot / 16,
        shot == 0,
    ]
    screen = []
    for a in (0, 1):
        xx = z["x"][:, a]
        visible = z["seen"][:, a] & frame(xx, xx[:, :, 10] > 0)[1] & (xx[:, :, 14, None] <= 0)
        screen.append(visible.any(2))
    screen = np.stack(screen, axis=2)
    heard, angles = audio(b, raw, z, t)

    def state(w):
        x = z["x"][u, 0, w]
        old = z["x"][u, 2, w]
        moments = z["activity"][u, w]
        equip = z["kit"][u, w]
        gap = z["dist"][u, 0, :, w].min(1)
        return np.c_[
            x[:, 5] / 100,
            x[:, 6] / 100,
            x[:, 7] / 5000,
            x[:, 8] == 0,
            x[:, 9] > 0,
            x[:, 10] > 0,
            x[:, 14] > 0,
            equip[:, 0],
            equip[:, 12] == 5,
            equip[:, 12] == 4,
            x[:, 11],
            norm(x[:, :2] - old[:, :2]) / 120,
            abs(wrap(x[:, 3] - old[:, 3])) / 90,
            x[:, 5] < old[:, 5],
            moments[:, 0] < 64,
            np.exp(-gap / 750),
            np.exp(-moments[:, 2] / 16),
            z["counter"][u, w],
        ]

    def sound(w):
        a = np.arange(len(w))
        pulse = heard[a, w % 5].reshape(-1, 2, 4)
        yaw = angles[a, w % 5].reshape(-1, 2, 4)
        aim = cosine(yaw - z["x"][u, 0, w, 3, None, None])
        before = cosine(yaw - z["x"][u, 2, w, 3, None, None])
        return np.c_[
            pulse[:, :, :2].sum(2),
            pulse[:, :, 2:].sum(2),
            (pulse * aim).sum(2),
            (pulse * np.exp(6 * (aim - 1))).max(2),
            (pulse * (aim - before)).sum(2),
        ]

    delta = z["x"][u, 0, j, :3] - z["x"][u, 0, i, :3]
    dr = unit(delta)
    one, two = ray(z["x"][u, 0, i]), ray(z["x"][u, 0, j])
    move = (current - previous)[:, :, :3]
    a = np.arange(len(u))
    pair = np.c_[
        t["dist"] / 750,
        dot(one, two),
        dot(one, dr),
        dot(two, dr),
        dot(dr, move[a, i]) / 120,
        dot(dr, move[a, j]) / 120,
        delta[:, 2] / 100,
    ]
    actor, partner = screen[u, i], screen[u, j]
    t.update(
        view=actor.any(1),
        peer_view=partner.any(1),
        step=heard[a, i % 5, :4].any(1),
        gun=heard[a, i % 5, 4:].any(1),
        peer_step=heard[a, j % 5, :4].any(1),
        peer_gun=heard[a, j % 5, 4:].any(1),
    )
    common = np.c_[team_state, state(i), state(j), pair]
    own = sound(i)
    other = sound(j)
    active = np.c_[common, actor, own]
    friend = np.c_[active, partner]
    full = np.c_[friend, other]
    probes = probe(d, t, z)
    r = probes["ray"]
    t.update(shared=r[:, 4] > 0, framed=r[:, 6] > 0, enter=r[:, 16] > 0)
    return dict(
        basic=full,
        own=active,
        full=np.c_[full, r],
        mute=np.c_[common, actor, partner, r],
        blind=np.c_[common, own, other, r],
        rotated=np.c_[active, screen[u, k], sound(k), r],
        **{key: np.c_[full, value] for key, value in probes.items() if key != "ray"},
    )


PRIMARY = ("fire", "stopped")
MORE = ("event", "safe", "damage", "loss", "peer_loss", "trade", "win")


def race(fire, stopped):
    z = np.c_[fire, stopped, 1 - fire - stopped].clip(0, 1)
    return z / z.sum(1, keepdims=True)


def predict(d, t, y, x):
    group, panel = folds(d, t["r"])
    out = {s: {} for s in panel}
    start = time.monotonic()
    fire, stop = y["fire"], y["stopped"]
    loss = y["loss"]
    classes = np.select([stop, fire & loss, fire, loss], [4, 3, 2, 1], 0)
    assert (stop <= loss).all()
    coding = 4 * np.eye(5)[:, 1:]
    for mode, data in x.items():
        main = mode in ("basic", "full")
        names = PRIMARY + MORE if main else PRIMARY
        labels = np.column_stack([y[q] for q in names]).astype(float)
        for split, parts in panel.items():
            if split != "strict" and not main:
                continue
            preds = {}
            for f, (a, b) in enumerate(parts):
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()
                lhs = data[tr]
                mu = lhs.mean(0)
                sd = lhs.std(0).clip(0.05)
                v = np.c_[np.ones(len(lhs)), ((lhs - mu) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), ((data[te] - mu) / sd).clip(-5, 5)]

                def save(key, arr, preds=preds, te=te):
                    preds.setdefault(key, np.full(len(te), np.nan))[te] = arr

                fit = logits(v, labels[tr], steps=16)
                if not main:
                    # Same rare-outcome Newton update as in the nine-task fits.
                    p = expit(v @ fit[:, 1])
                    reg = 300 * np.eye(v.shape[1])
                    reg[0, 0] = 0
                    h = v.T @ ((p * (1 - p))[:, None] * v) + reg
                    fit[:, 1] -= np.linalg.solve(h, v.T @ (p - labels[tr, 1]) + reg @ fit[:, 1])
                direct = dict(zip(names, expit(w @ fit).T, strict=True))
                if f == 0 and split == "strict" and mode == "full":
                    print(
                        "initial split max deviations vs converged",
                        [
                            (
                                k,
                                round(
                                    float(abs(direct[k] - expit(w @ logistic(v, labels[tr, m], penalty=300))).max()), 7
                                ),
                            )
                            for m, k in enumerate(names)
                        ],
                    )
                for key, value in direct.items():
                    save(key, value)
                if mode != "full":
                    continue

                def cond(use, values, v=v, w=w, tr=tr):
                    return expit(w @ logistic(v[use[tr]], values[tr][use[tr]], penalty=160))

                total = direct["event"]
                dead = total * cond(y["event"], stop)
                reply = total - dead
                save("stage_fire", reply)
                save("stage_stopped", dead)
                hit = cond(fire, y["damage"])
                save("stage_damage", reply * hit)
                save("stage_trade", direct["peer_loss"] * cond(y["peer_loss"], y["trade"]))
                lost = cond(fire, loss)
                save("stage_safe", reply * (1 - lost))
                no_call = cond(~y["event"], loss)
                probs = np.c_[
                    (1 - total) * (1 - no_call), (1 - total) * no_call, reply * (1 - lost), reply * lost, dead
                ]
                np.testing.assert_allclose(probs.sum(1), 1, atol=1e-9)
                save("stage_loss", probs[:, 1] + probs[:, 3] + probs[:, 4])
                fit = logistic(np.c_[v, coding[classes[tr]]], y["win"][tr], penalty=300)
                values = expit((w @ fit[:-4])[:, None] + coding @ fit[-4:])
                save("stage_win", (values * probs).sum(1))
            assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in preds.values())
            preds["race"] = race(preds["fire"], preds["stopped"])
            if mode == "full":
                preds["stage_race"] = race(preds["stage_fire"], preds["stage_stopped"])
            out[split][mode] = preds
            print(
                mode,
                split,
                round(time.monotonic() - start, 2),
                round(float(((preds["race"] - race(fire.astype(float), stop.astype(float))) ** 2).sum(1).mean()), 7),
                flush=True,
            )
    return out


def slices(t):
    all_ = t["r"] >= 0
    u = t["u"]
    hidden = ~t["view"]
    late = t["age"] > 0

    def early(sel):
        idx = first(t["r"], t["tick"], np.zeros(len(u)), sel)
        return sel & np.isin(u, u[idx])

    return dict(
        all=all_,
        first=early(all_),
        t=t["side"] == 0,
        ct=t["side"] == 1,
        hidden=hidden,
        open=hidden & t["peer_view"],
        quiet=hidden & ~t["peer_view"],
        immediate=~late,
        late=late,
        first_late=early(late),
        single=t["n"] == 1,
        other=t["k"] != t["j"],
        enter=t["enter"],
        clear=t["shared"],
        blocked=~t["shared"],
    )


def assess(d, t, y, panel, rows):
    r = t["r"]
    truth = {**y, "race": race(y["fire"].astype(float), y["stopped"].astype(float))}
    for name, mask in slices(t).items():
        main = name in ("all", "first", "late", "first_late")
        for s, modes in panel.items():
            if not main and s != "strict":
                continue
            full = modes["full"]
            basic = modes["basic"]
            ci = bootstrap(d, r[mask])

            def compare(key, model, ref, a, b, scope=name, s=s, m=mask, ci=ci):
                target = truth[key]
                score = (a[m] - target[m]) ** 2
                base = (b[m] - target[m]) ** 2
                q = {}
                if target.ndim == 2:
                    score, base = score.sum(1), base.sum(1)
                else:
                    q = dict(pred=a[m].mean(), hits=target[m].sum(), observed=target[m].mean())
                rows.append(
                    dict(
                        kind="brier",
                        scope=scope,
                        split=s,
                        target=key,
                        model=model,
                        ref=ref,
                        n=len(score),
                        score=score.mean(),
                        base=base.mean(),
                        **q,
                        **ci(base - score),
                    )
                )

            for key in ("race", "fire", "stopped", "safe", "damage", "loss", "trade"):
                compare(key, "full", "basic", full[key], basic[key])
                if main or key == "race":
                    compare(key, "stage", "full", full["stage_" + key], full[key])
            if s == "strict" and name in ("all", "hidden", "late", "other"):
                for k, q in modes.items():
                    if k not in ("basic", "full"):
                        compare("race", "full", k, full["race"], q["race"])
            if main:
                # Same physical clock can involve both sides. Keep each side separate.
                _, idx, g = np.unique(2 * t["u"][mask] + t["side"][mask], return_index=True, return_inverse=True)
                rows_used = np.flatnonzero(mask)[idx]
                win = y["win"][rows_used]
                assert (win[g] == y["win"][mask]).all()
                version = dict(basic=basic["win"], full=full["win"], stage=full["stage_win"])
                avg = {k: np.bincount(g, v[mask]) / np.bincount(g) for k, v in version.items()}
                scores = {k: (v - win) ** 2 for k, v in avg.items()}
                ci_win = bootstrap(d, r[rows_used])
                for a, b in [("full", "basic"), ("stage", "full"), ("stage", "basic")]:
                    rows.append(
                        dict(
                            kind="brier",
                            scope=name,
                            split=s,
                            target="win",
                            model=a,
                            ref=b,
                            n=len(win),
                            score=scores[a].mean(),
                            base=scores[b].mean(),
                            pred=avg[a].mean(),
                            hits=win.sum(),
                            observed=win.mean(),
                            **ci_win(scores[b] - scores[a]),
                        )
                    )
        if name in ("all", "hidden", "open", "quiet", "late", "ct", "t"):
            for how, idx in dict(
                total=mask,
                framed=mask & t["framed"],
                unframed=mask & ~t["framed"],
                shared=mask & t["shared"],
                blocked=mask & ~t["shared"],
                step=mask & t["peer_step"],
                gun=mask & t["peer_gun"],
                enter=mask & t["enter"],
            ).items():
                rows.append(
                    dict(kind="rates", scope=name, model=how, n=idx.sum(), **{k: v[idx].sum() for k, v in y.items()})
                )


def alerts(d, t, y, p, rows):
    for scope in ("all", "late"):
        mask = slices(t)[scope]
        for key, levels in dict(
            fire=(0.35, 0.50, 0.65, 0.8), stopped=(0.05, 0.1, 0.2), trade=(0.05, 0.1, 0.15), damage=(0.2, 0.3, 0.5)
        ).items():
            pred = p[key]
            for lo, hi in pairwise((0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01)):
                a = mask & (pred >= lo) & (pred < hi)
                if a.any():
                    rows.append(
                        dict(
                            kind="calibration",
                            scope=scope,
                            split="strict",
                            target=key,
                            model="full",
                            n=a.sum(),
                            cut=lo,
                            hits=y[key][a].sum(),
                            observed=y[key][a].mean(),
                            pred=pred[a].mean(),
                        )
                    )
            for cut in levels:
                idx = first(t["r"], t["tick"], pred, mask & (pred >= cut))
                if not len(idx):
                    continue
                hits = idx[y[key][idx]]
                lead = t[dict(fire="action", stopped="loss", trade="revenge", damage="deal")[key]][hits] / 64
                rows.append(
                    dict(
                        kind="call",
                        scope=scope,
                        split="strict",
                        target=key,
                        model="full",
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(t["r"][mask])),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=pred[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        stopped=y["stopped"][idx].sum(),
                        safe=y["safe"][idx].sum(),
                        damage=y["damage"][idx].sum(),
                        trade=y["trade"][idx].sum(),
                    )
                )
                if scope != "all" or (key, cut) not in (("fire", 0.5), ("stopped", 0.1)):
                    continue
                for side in (0, 1):
                    sub = idx[t["side"][idx] == side]
                    for case in (
                        y[key] & y["trade"],
                        y[key] & ~y["trade"],
                        ~y[key] & y["stopped"],
                        ~y[key] & y["fire"],
                    ):
                        use = sub[case[sub]]
                        if len(use):
                            k = use[np.argmax(pred[use])]
                            desc = d.iloc[t["r"][k]]
                            cols = (
                                "age",
                                "recent",
                                "action",
                                "loss",
                                "peer_loss",
                                "deal",
                                "view",
                                "peer_view",
                                "shared",
                                "framed",
                                "enter",
                            )
                            print(
                                "example",
                                key,
                                desc.pair,
                                desc["map"],
                                desc["round"],
                                t["tick"][k],
                                "CT" if side else "T",
                                t["j"][k] % 5 + 1,
                                t["i"][k] % 5 + 1,
                                round(float(pred[k]), 4),
                                {q: int(t[q][k]) for q in cols},
                                "trade",
                                y["trade"][k],
                                "win",
                                y["win"][k],
                                flush=True,
                            )


def main():
    ds = load()
    z = read()
    d = ds[0]
    t = cohort(z)
    y = targets(ds, t)
    x = inputs(ds, z, t)
    assert all(np.isfinite(v).all() for v in x.values())
    panel = predict(d, t, y, x)
    rows = []
    assess(d, t, y, panel, rows)
    alerts(d, t, y, panel["strict"]["full"], rows)
    df = pd.DataFrame(rows)
    df.to_csv(FILE, index=False, float_format="%.9f")
    print(
        df.query("kind=='brier' and scope=='all' and split=='strict'")[
            ["target", "model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
