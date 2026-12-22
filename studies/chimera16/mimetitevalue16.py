"""Mimetite. Can a recent sound event predict a turn before a line opens?

Development replay data, one query every eight ticks from the trade to
one second later. Include live rivals whose four body rays are blocked
by static geometry. A turn within four future samples must
precede the first clear sample. Both players and the round must still
be active. Ending, death and first clearance compete with turns.
An apparent turn needs at least eight degrees of camera rotation,
at least eight degrees of improved alignment to both the original
bearing and the moving foe, and error within twelve degrees of the foe.
Specific adds a six-degree margin over every other live opponent at that
sample. Aiming and clearance between samples remain unobserved.

New excludes all earlier direct damage this round and any sampled clear
line since two seconds before the trade. Shot and step signals are demo
emissions, with no claim of audibility or intent. Compare candidate
rival signals with rotated living rivals and one-second earlier
signals. Fired and stepped count messages in the last 16 ticks including
the query. Stable requires less than 4.8 degrees of movement and less
than 3 degrees of absolute angular progress over the last eight ticks.
First uses the first blocked query per trade and rival. Represent current geometry, approach speed, projected path,
recent aim momentum and competing targets. Outcomes never enter the
forecasts. All coordinates are spectator information. Series intervals
hold forecasts fixed, excluding search and refit uncertainty. Repeated
fits share the initial in-memory replay extract.
"""

import filecmp
import os
import time
from pathlib import Path

import adamitevalue16 as a
import erythritevalue16 as e
import linaritevalue16 as l
import numpy as np
import pandas as pd
import roselitevalue16 as q
from pectolitevalue16 import ar, bu, c, j, logistic, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-mimetitevalue.csv"
REPORT = q.OUT / "mimetitevalue.csv"


def prepare(d, events, records, pose, stats, items, start):
    n = len(records)
    stop = l.rounds(d.iloc[records[:, 0]].reset_index(drop=True))
    later = e.trace(d, records, pose[8 * n :], start[8 * n :], stop)
    bank = a.history(d, records, pose, start, stop, later)
    full, physical, seen = bank
    idx = np.repeat(np.arange(n), 9)
    step = 16 + np.tile(np.arange(9), n)
    r, t, b = records[idx, :3].T
    lag = (step - 16) * 8
    now = t + lag
    hp = full[step, idx, :, 5]
    alive = hp > 0
    enemies = (b[:, None] // 5 != np.arange(10) // 5) & alive
    blocked = enemies & ~physical[step, idx]
    good = (now < stop[idx]) & alive[np.arange(len(idx)), b] & blocked.any(1)
    rows = np.flatnonzero(good)
    z = dict(
        r=r[rows],
        t=now[rows],
        b=b[rows],
        lag=lag[rows],
        step=step[rows],
        event=idx[rows],
        foes=enemies[rows],
        blocked=blocked[rows],
        end=stop[idx[rows]],
    )
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["t"] - start[z["event"]]) / 64
    memory = a.evidence(z, events, z["lag"], z["event"], bank)
    print("cohort", len(frame), z["blocked"].sum(), len(np.unique(z["r"])))
    return frame, z, bank, memory


def transitions(z, events, bank):
    x, physical, _ = bank
    b = z["b"]
    n = len(b)
    step = z["step"]
    idx = z["event"]
    team = z["foes"]
    r = np.arange(n)
    cur = x[step, idx]
    start = cur[r, b, None]
    origin = w.h.face(start)
    initial = j.e.angles(start, cur, origin)
    turn = np.full((n, 10), 999)
    unique = turn.copy()
    opening = turn.copy()
    valid = z["blocked"].copy()
    rival = np.arange(10)
    for i in range(1, 9):
        dt = 8 * i
        now = x[step + i, idx]
        source = now[r, b, None]
        live = (now[:, :, 5] > 0) & (source[:, :, 5] > 0) & (z["t"] + dt < z["end"])[:, None]
        clear = physical[step + i, idx]
        opening = np.where((opening == 999) & clear & live, dt, opening)
        valid &= live & ~clear
        if i > 4:
            continue
        camera = w.h.face(source)
        err = j.e.angles(source, now, camera)
        gain = j.e.angles(source, now, origin) - err
        fixed = initial - j.e.angles(start, cur, camera)
        move = w.h.angle(camera, origin)
        eligible = valid & (err <= 12) & (move >= 8) & (gain >= 8) & (fixed >= 8)
        turn = np.where(eligible & (turn == 999), dt, turn)
        other = np.where(live & team, err, 999)
        best = other.argmin(1)
        other[r, best] = 999
        isolated = eligible & (best[:, None] == rival) & (other.min(1)[:, None] >= err + 6)
        unique = np.where(isolated & (unique == 999), dt, unique)
    assert ((turn == 999) | (turn < opening)).all()
    rows, ev = c.window(events, z["r"], z["t"], 64)
    _, tick, src, dst, gun, kind, hp = ev.T
    good = (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def first(ok, slot):
        out = np.full_like(turn, 999)
        use = good & ok
        np.minimum.at(out, (rows[use], slot[use]), tick[use] - z["t"][rows[use]])
        return out

    sent = first(src == b[rows], dst)
    received = first(dst == b[rows], src)
    encounter = np.minimum(sent, received)
    clean = (turn <= 32) & (turn < encounter)
    targets = dict(
        turn=turn <= 32,
        specific=unique <= 32,
        early=turn <= 16,
        late=(turn > 16) & (turn <= 32),
        clean=clean,
        then_open=clean & (opening <= 64),
        then_contact=clean & (encounter <= 64),
        contact=encounter <= 64,
    )
    times = dict(turn=turn, opening=opening, sent=sent, received=received)
    return targets, times


def projected(frame, z, bank, rows, foe):
    x = bank[0]
    step = z["step"][rows]
    event = z["event"][rows]
    b = z["b"][rows]
    main = x[step, event, b]
    rival = x[step, event, foe]
    q1 = main[:, :3] - x[step - 1, event, b, :3]
    q2 = rival[:, :3] - x[step - 1, event, foe, :3]
    projected = np.zeros((len(rows), 4), "f")
    for name in frame["map"].unique():
        keep = np.flatnonzero(frame["map"].to_numpy()[rows] == name)
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = q.rtcore_scene.EmbreeScene()
        mesh = q.TriangleMesh(scene, tri)

        def move(p, v, k, scene=scene, keep=keep):
            base = p[keep].copy()
            eye = w.h.eye(base)
            delta = v[keep] * k
            free = q.clear(scene, eye, eye + delta)
            base[:, :3] += delta * free[:, None]
            return base

        for i, k in enumerate((1, 2, 4, 8)):
            u, v = move(main, q1, k), move(rival, q2, k)
            projected[keep, i] = q.cast(scene, u, v).mean(1)
        del mesh, scene, tri
    return projected


def emissions(z, events):
    rows, ev = c.window(events, z["r"], z["t"] - 128, 128)
    _, t, src, _, gun, kind, _ = ev.T
    dt = z["t"][rows] - t
    n = len(z["r"])

    def last(mask):
        out = np.full((n, 10), 999)
        ok = (src >= 0) & mask
        np.minimum.at(out, (rows[ok], src[ok]), dt[ok])
        return out

    return last((kind == 2) & (gun == 1)), last(kind == 3)


def inputs(frame, z, bank, memory, events):
    rows, foe = np.nonzero(z["blocked"])
    b = z["b"][rows]
    idx, step = z["event"][rows], z["step"][rows]
    full = bank[0]
    u = full[step, idx, b]
    v = full[step, idx, foe]
    ev = w.h.face(u)
    diff = v[:, :3] - u[:, :3]
    dist = c.norm(diff)
    near = np.exp(-dist / 950)
    err = j.e.angles(u, v, ev)
    aim = np.exp(-err / 24)
    sharp = np.exp(-err / 8)
    drift = []
    for k in (1, 2, 4):
        old = full[step - k, idx, b]
        facing = w.h.face(old)
        gain = j.e.angles(u, v, facing) - err
        speed = w.h.angle(facing, ev)
        drift.extend(
            [gain.clip(-40, 40) / 25, speed.clip(max=50) / 30, (gain >= 4).astype(float), aim * gain.clip(-30, 30) / 20]
        )
    path = projected(frame, z, bank, rows, foe)
    du = u[:, :3] - full[step - 1, idx, b, :3]
    dv = v[:, :3] - full[step - 1, idx, foe, :3]
    toward = ((dv - du) * c.unit(diff)).sum(1)
    gap = np.minimum(abs(err - 18), 90)
    orient = np.exp(-j.e.angles(v, u, w.h.face(v)) / 15)
    now = full[z["step"], z["event"]]
    actor = now[np.arange(len(now)), z["b"], None]
    ray = j.e.angles(actor, now, w.h.face(actor))
    other = z["foes"][rows] & (np.arange(10) != foe[:, None])
    nearest = np.where(other, ray[rows], 999).min(1)
    rivals = np.exp(-nearest / 15)
    crowd = (bank[1][z["step"], z["event"]] & z["foes"]).sum(1)
    shot, step_sound = emissions(z, events)
    base = np.c_[
        near,
        near**2,
        aim,
        aim**2,
        sharp,
        orient,
        aim * near,
        sharp * near,
        err.clip(max=100) / 100,
        gap / 60,
        (err < 8),
        (err < 12),
        (err < 25),
        (err < 45),
        abs(diff[:, 2]).clip(max=400) / 150,
        toward / 30,
        c.norm(du) / 30,
        c.norm(dv) / 30,
        z["lag"][rows] / 64,
        u[:, 5] / 100,
        v[:, 5] / 100,
        np.exp(-shot[rows, b] / 24),
        rivals,
        aim * rivals,
        crowd[rows] / 3,
        other.sum(1) / 3,
        path,
        path.max(1) * aim,
    ]
    geo = np.c_[base, *drift]
    current = memory["current"]
    old = memory["older"]
    peer = c.rotate(z["foes"])[rows, foe]
    contact = memory["state"][rows, foe]
    state = np.c_[geo, contact, current[rows, foe, :5]]

    def signal(data, h):
        g = data[rows, h, 5]
        s = data[rows, h, 6]
        return np.stack([g, s, g * aim, s * aim, g * near, s * near, g * (err < 45), s * (err < 45)], 1)

    sound = signal(current, foe)
    feat = dict(
        static=base,
        geometry=geo,
        history=state,
        cue=np.c_[state, sound],
        earlier=np.c_[state, signal(old, foe)],
        wrong=np.c_[state, signal(current, peer)],
        gun=np.c_[state, sound[:, ::2]],
        step=np.c_[state, sound[:, 1::2]],
    )
    fresh = ~memory["known"][rows, foe] & ~memory["ever"][rows, foe]
    fired = shot[rows, foe] <= 16
    walked = step_sound[rows, foe] <= 16
    stable = (abs(drift[0]) < 0.12) & (drift[1] < 0.16)
    first = np.unique(np.c_[idx, foe], axis=0, return_index=True)[1]
    pair = np.zeros(len(rows), bool)
    pair[first] = True
    subsets = dict(
        all=np.ones(len(rows), bool),
        first=pair,
        new=fresh,
        stable=stable,
        early=z["lag"][rows] <= 16,
        close=dist < 900,
        multiple=peer != foe,
        risk=(err >= 8) & (err <= 60),
        fired=fired,
        stepped=walked,
        either=fired | walked,
        quiet=~fired & ~walked,
        step_only=walked & ~fired,
        gun_only=fired & ~walked,
        stable_new=fresh & stable,
        stable_new_step=fresh & stable & walked,
        stable_new_shot=fresh & stable & fired,
        stable_new_quiet=stable & fresh & ~(fired | walked),
        new_shot=fresh & fired,
        new_step=fresh & walked,
        new_quiet=fresh & ~(fired | walked),
        stable_shot=stable & fired,
        stable_step=stable & walked,
        stable_quiet=stable & ~(fired | walked),
    )
    clocks = dict(shot=shot[rows, foe], step=step_sound[rows, foe], err=err, dist=dist)
    return rows, foe, feat, subsets, clocks


def compare(out, frame, split, target, raw, groups):
    for scope, mask in groups.items():
        if scope not in (
            "all",
            "first",
            "new",
            "multiple",
            "risk",
            "stable",
            "either",
            "fired",
            "stepped",
            "stable_new",
        ):
            continue
        use = np.flatnonzero(mask)
        sub = frame.iloc[use]
        for key, pred in raw.items():
            if key not in ("turn", "specific") and scope not in ("all", "new"):
                continue
            active = list(pred)
            p = np.column_stack([v[use] for v in pred.values()])
            y = target[key][use]
            cost = (p - y[:, None]) ** 2
            for main in ("cue", "log_cue"):
                if main not in active:
                    continue
                idx = active.index(main)
                gain = cost - cost[:, [idx]]
                ci = c.intervals(sub, np.ones(len(use)), gain)
                for col, ref in enumerate(active):
                    if ref == main or (main == "log_cue" and ref not in ("log_history", "cue")):
                        continue
                    out.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=key,
                            model=main,
                            ref=ref,
                            n=len(use),
                            score=cost[:, idx].mean(),
                            base=cost[:, col].mean(),
                            gain=gain[:, col].mean(),
                            positive=y.sum(),
                            observed=y.mean(),
                            forecast=p[:, idx].mean(),
                            series_low=ci["series_low"][col],
                            series_high=ci["series_high"][col],
                        )
                    )


def observed(out, frame, target, raw, groups):
    for name, mask in groups.items():
        take = np.flatnonzero(mask)
        sub = frame.iloc[take]
        y = np.column_stack([t[take] for t in target.values()]).astype(float)
        base = np.column_stack([raw[k]["history"][take] for k in target])
        diff = y - base
        band = c.intervals(sub, np.ones(len(take)), np.c_[y, diff])
        for i, key in enumerate(target):
            out.append(
                dict(
                    split="observed",
                    scope=name,
                    task=key,
                    model="history",
                    n=len(take),
                    positive=y[:, i].sum(),
                    forecast=base[:, i].mean(),
                    observed=y[:, i].mean(),
                    residual=diff[:, i].mean(),
                    series_low=band["series_low"][i],
                    series_high=band["series_high"][i],
                    res_low=band["series_low"][i + len(target)],
                    res_high=band["series_high"][i + len(target)],
                )
            )


def examples(out, z, frame, r, b, times, clocks, groups, target, raw):
    tt = times["turn"][r, b]
    for key in ("cue", "history", "log_cue"):
        for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
            p = raw["turn"][key]
            ok = np.flatnonzero(p >= cut)
            if len(ok) < 10:
                continue
            idx = ok[np.lexsort((-p[ok], z["t"][r[ok]], z["r"][r[ok]]))]
            idx = idx[np.unique(z["r"][r[idx]], return_index=True)[1]]
            y = target["turn"][idx]
            if len(idx) < 8:
                continue
            ci = c.intervals(frame.iloc[idx], np.ones(len(idx)), y[:, None])
            out.append(
                dict(
                    split="alert",
                    scope="first",
                    task="turn",
                    model=key,
                    cut=cut,
                    n=len(idx),
                    positive=y.sum(),
                    observed=y.mean(),
                    forecast=p[idx].mean(),
                    miss=(~y).sum(),
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                    lead=np.median(tt[idx[y]]) / 64 if y.any() else None,
                )
            )
    for name in ("new_shot", "new_step"):
        for good in (True, False):
            eligible = groups[name] & groups["stable"]
            if good:
                eligible &= target["specific"] & target["then_open"]
            else:
                eligible &= ~target["turn"]
            ii = np.flatnonzero(eligible)
            if not len(ii):
                continue
            predicted = raw["turn"]["log_cue"]
            k = ii[predicted[ii].argmax()]
            f = frame.iloc[k]
            print(
                "case",
                name,
                good,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[k]],
                "trader foe",
                z["b"][r[k]],
                b[k],
                "step shot ages",
                clocks["step"][k],
                clocks["shot"][k],
                "err",
                round(clocks["err"][k], 2),
                "prob",
                round(predicted[k], 3),
                "turn open dealt received",
                *[t[r[k], b[k]] for t in times.values()],
            )


def evaluate(pack, dest):
    began = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = prepare(*pack)
    y, times = transitions(z, events, bank)
    r, b, feature, groups, clocks = inputs(frame, z, bank, memory, events)
    target = {key: val[r, b] for key, val in y.items()}
    truth = np.column_stack(list(target.values()))
    x, keys = bu.shared(feature, np.empty((len(r), 0)))
    print("support", x.shape, {k: int(v.sum()) for k, v in target.items()}, round(time.monotonic() - began, 1))
    out = []
    sub = frame.iloc[r].reset_index(drop=True)
    for s, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        fit = ar.fit(x, keys, truth, cv, r)
        raw = {k: {name: p[:, i] for name, p in fit.items()} for i, k in enumerate(target)}
        for name in ("cue", "history"):
            raw["turn"]["log_" + name] = logistic(
                feature[name], cv, r, target["turn"].astype(float), np.ones(len(frame), bool)
            )
        print(
            s,
            round(time.monotonic() - began, 1),
            {k: round(float(((p - target["turn"]) ** 2).mean()), 6) for k, p in raw["turn"].items()},
        )
        compare(out, sub, s, target, raw, groups)
        if s == "strict":
            observed(out, sub, target, raw, groups)
            examples(out, z, sub, r, b, times, clocks, groups, target, raw)
    tab = pd.DataFrame(out)
    assert not tab.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    tab.to_csv(dest, index=False, float_format="%.9f")
    print(len(tab), round(time.monotonic() - began, 1))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = q.trades()
    study(*pack, *a.scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()
