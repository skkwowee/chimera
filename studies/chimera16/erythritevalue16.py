"""Erythrite. Do post-trade aim changes predict recontact through cover?

Development replay analysis. Condition on an active Roselite trade and
either +32 or +64 ticks of survival. Keep the two clocks separate.
Trace both present and prior sight every eight ticks. Blocked means
all four static body rays are blocked, independent of smoke and flash.
Open is the first sampled clear body ray with no estimated smoke or
flash denial before the round or either player ends, through +64.
Deaths and round endings compete with an opening. Post-query poses
enter only labels. An opening and a hit can occur between samples.

A turn aligns the trader within twelve degrees of a living rival, with
at least eight degrees improvement over the trade orientation applied
to the same present target. Require eight degrees of actual camera
rotation. This detects apparent reorientation. Intended targets remain
unknown. Crosshair estimates use opponent coordinates available
only to a spectator. Do not use these as player-side advice.

Compare Linarite's per-foe active and frozen directions with projected
crossings, alignment at the forecast opening and recent turn history.
Edge probes whether lateral shifts of 32 or 96 units on either side
open a ray. Fused adds these probes to Transfer. Alerts use Transfer.
Alerts choose the highest scorer at a round's earliest qualifying
reading. First pair scores use every blocked foe at the round's first
eligible clock. The hidden subset has no previous clear sight sample
since the trade. Pressure means incoming damage strictly before outgoing
damage within the next second. Team pressure includes all living rivals.

Reverse motion and rotate history among live foes as controls. The Wrong
control tests pair-level identity only. Per-column maxima and sums are
unchanged by a permutation, making Wrong and Transfer identical for team
scoring. Team win forecasts average conditional training prices over
predicted five-second casualty balances.
Intervals resample series at fixed forecasts, excluding selection and
refitting. Reproducibility runs reuse one raw pose and weapon scan.
"""

import filecmp
import os
import time
from pathlib import Path

import linaritevalue16 as l
import numpy as np
import pandas as pd
from linaritevalue16 import OUT, ar, bu, c, j, jo, q, w
from sight16 import TriangleMesh, rtcore_scene

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-erythritevalue.csv"
REPORT = OUT / "erythritevalue.csv"
CLOCK = np.arange(0, 129, 16)
DT = (0, 32, 64)


def scan(world, records):
    x = np.tile(records, (len(CLOCK), 1))
    x[:, 1] += np.repeat(CLOCK, len(records))
    return q.scan(world, x)


def rounds(frame):
    end = np.zeros(len(frame), int)
    for (series, demo), ix in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as data:
            end[ix] = data["rounds"][frame.iloc[ix]["round"].to_numpy(int) - 1, 1]
    return end


def positions(d, events, records, pose, stats, items, start):
    r, t, b, f, prior, v = records.T
    n = len(r)
    rows = np.r_[0:n, 2 * n : 3 * n, 4 * n : 5 * n]
    pose, stats, items, start = (u[rows] for u in (pose, stats, items, start))
    settled = rounds(d.iloc[r].reset_index(drop=True))
    time = np.repeat(DT, n)
    take = np.arange(len(time)) % n
    x = pose[:, -1]
    index = np.arange(len(x))
    alive = x[:, :, 5] > 0
    same = np.arange(10) // 5 == b[take, None] // 5
    still = alive[index, b[take]] & ~alive[index, f[take]] & ~alive[index, v[take]] & (alive & ~same).any(1)
    eligible = still & still[take] & (t[take] + time < settled[take])
    assert (eligible[:n] <= still[:n]).all()
    use = np.flatnonzero(eligible)
    keep = take[use]
    lag = time[use]
    frame = d.iloc[r[keep]].reset_index(drop=True)
    frame["seconds"] = (t[keep] + lag - start[use]) / 64
    z = dict(
        r=r[keep],
        t=t[keep] + lag,
        b=b[keep],
        f=f[keep],
        v=v[keep],
        old=(t - prior)[keep],
        same=same[use],
        live=alive[use],
        x=pose[use],
        stats=stats[use],
        items=items[use],
    )
    y, info = q.labels(frame, z, events)
    lines = q.lanes(frame, z)
    stock, pool, _, enemy = q.features(frame, z, info, lines)
    lookup = np.full(n, -1)
    lookup[use[lag == 0]] = np.flatnonzero(lag == 0)
    base = lookup[keep]
    assert np.all(base >= 0)
    np.testing.assert_array_equal(z["t"][base] + lag, z["t"])
    print("cohorts", np.unique(lag, return_counts=True)[1])
    return frame, z, y, info, lines, stock, pool, enemy, lag, base, keep, settled


def trace(world, records, pose, start, settled):
    # Every odd multiple of eight comes from the exact intermediate tick
    # in the following 16-tick stack. The last pose is never interpolated.
    n = len(records)
    full = pose.reshape(len(CLOCK), n, 3, 10, -1)
    history = np.concatenate(
        [full[0:1, :, -1], full[1:, :, 1:].transpose(0, 2, 1, 3, 4).reshape(-1, n, 10, pose.shape[-1])], 0
    )
    np.testing.assert_array_equal(history[::2], full[:, :, -1])
    x = history.reshape(-1, 10, pose.shape[-1])
    rr = np.tile(np.arange(n), len(history))
    r, t, b = records[rr, :3].T
    now = t + 8 * np.repeat(np.arange(len(history)), n)
    frame = world.iloc[r].reset_index(drop=True)
    frame["seconds"] = (now - start[rr]) / 64
    cloud = q.clouds(frame)
    i = np.arange(len(x))
    p = x[i, b]
    live = x[:, :, 5] > 0
    active = live & (np.arange(10) // 5 != b[:, None] // 5) & live[i, b, None] & (now[:, None] < settled[rr, None])
    flash = (p[:, 14] > 8 / 64) & (p[:, 14] != np.roll(p[:, 14], n))
    flash[:n] = (p[:n, 14] > 8 / 64) & (p[:n, 14] != pose[rr[:n], 1, b[:n], 14])
    clear = np.zeros_like(live)
    seen = clear.copy()
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, h = np.nonzero(active[ix])
        k = ix[a]
        u, v = p[k], x[k, h]
        torso = v[:, :3].copy()
        torso[:, 2] += 45 - 14 * v[:, 11]
        clear[k, h] = q.cast(scene, u, v).any(1)
        seen[k, h] = clear[k, h] & ~q.obscured(cloud, k, w.h.eye(u), torso) & ~flash[k]
        del mesh, scene, tri
    return history, clear.reshape(-1, n, 10), seen.reshape(-1, n, 10)


def sequence(z, keep, lag, signals, lines, enemy):
    history, physical, seen = signals
    r = np.arange(len(keep))
    step = lag // 8
    b = z["b"]
    np.testing.assert_array_equal(history[step, keep], z["x"][:, -1])
    np.testing.assert_array_equal(seen[step, keep], lines[r, b, :, 0] > 0)
    blocked = enemy & ~physical[step, keep]
    prior = np.arange(9)[None, :] <= step[:, None]
    points = np.minimum(step[:, None], np.arange(9)[None, :])
    x = history[points, keep[:, None]]
    p = x[r[:, None], np.arange(9)[None, :], b[:, None]]
    line = seen[points, keep[:, None]]
    earlier = line & prior[:, :, None] & (points[:, :, None] < step[:, None, None])
    had = earlier.any(1)
    age = np.where(earlier, step[:, None, None] - points[:, :, None], 999).min(1)
    remembered = np.exp(-age / 4)
    face = w.h.face(p)
    angle = j.e.angles(p[:, :, None], x, face[:, :, None])
    minimum = np.where(prior[:, :, None], angle, 999).min(1)
    e = angle[:, -1]
    gain = j.e.angles(p[:, -1, None], x[:, -1], face[:, 0, None]) - e
    previous = j.e.angles(p[:, -1, None], x[:, -1], face[r, step.clip(2) - 2, None]) - e
    spin = w.h.angle(face[:, 0], face[:, -1])
    turned = (e <= 12) & (gain >= 8) & (spin[:, None] >= 8)
    lock = np.exp(-e / 12)
    sustained = ((angle <= 12) & prior[:, :, None]).sum(1) / (step[:, None] + 1)
    extra = np.stack(
        [
            had,
            remembered,
            np.exp(-minimum / 10),
            gain.clip(-30, 30) / 30,
            previous.clip(-20, 20) / 20,
            turned,
            turned * had,
            lock * blocked,
            lock * remembered,
            sustained,
            sustained * blocked,
        ],
        2,
    )
    # Look past the query only for this event label.
    future = seen[step[:, None] + np.arange(1, 9), keep[:, None]]
    lead = np.where(future, np.arange(8, 65, 8)[None, :, None], 999).min(1)
    return dict(blocked=blocked, had=had, turned=turned, err=e, gain=gain, extra=extra, lead=lead)


def paths(z, lines, sign):
    x = z["x"][:, -1]
    d = (x[:, :, :3] - z["x"][:, -2, :, :3]) / 8
    b = z["b"]
    r = np.arange(len(x))
    source = x[r, b, None]
    rays = lines[r, b, :, 1:4] if sign == 1 else lines[r, b, :, 4:]
    first = np.where(rays > 0, np.array([16, 32, 64]), 999).min(2)
    reach = first <= 64
    offset = sign * first.clip(max=64)[:, :, None]
    foe = x.copy()
    trader = np.broadcast_to(source, x.shape).copy()
    trader[:, :, :3] += d[r, b, None, :] * offset
    foe[:, :, :3] += d * offset
    error = j.e.angles(trader, foe, w.h.face(source))
    wait = np.exp(-first / 48)
    held = np.exp(-error / 10)
    present = np.exp(-j.e.angles(source, x, w.h.face(source)) / 10)
    reverse = j.e.angles(foe, trader, w.h.face(x))
    return np.stack(
        [
            reach,
            wait,
            held * wait,
            present * wait,
            (held - present) * reach,
            np.exp(-reverse / 10) * wait,
            rays.max(2),
            reach * (held > 0.5),
        ],
        2,
    )


def shoulder(frame, z, enemy):
    # Probe lateral movement margins on either side with frozen smoke.
    bank = q.clouds(frame)
    x = z["x"][:, -1]
    out = np.zeros((*enemy.shape, 6), "f")
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        rows, foe = np.nonzero(enemy[ix])
        r = ix[rows]
        trader = x[r, z["b"][r]]
        target = x[r, foe]
        axis = target[:, :3] - trader[:, :3]
        side = c.unit(np.c_[-axis[:, 1], axis[:, 0], axis[:, 2] * 0])
        for mover in range(2):
            old = target if mover else trader
            for width in (-96, -32, 32, 96):
                probe = old.copy()
                probe[:, :3] += side * width
                ok = q.clear(scene, w.h.eye(old), w.h.eye(probe))
                u, v = (trader, probe) if mover else (probe, target)
                chest = v[:, :3].copy()
                chest[:, 2] += 45 - 14 * v[:, 11]
                los = q.cast(scene, u, v).mean(1) * ok * ~q.obscured(bank, r, w.h.eye(u), chest)
                aim = np.exp(-j.e.angles(u, v, w.h.face(trader)) / 12)
                delta = np.column_stack([los, los * (abs(width) == 32), los * aim])
                section = slice(3 * mover, 3 * mover + 3)
                out[r, foe, section] = np.maximum(out[r, foe, section], delta)
        del mesh, scene, tri
    return out


def outcomes(z, events, info, detail, enemy, base, lag, lines, targets, timing):
    truth, features = l.by_enemy(z, lines, enemy, info, events, lag, base, targets, timing)
    r, ev = c.window(events, z["r"], z["t"], 64)
    _, clock, src, dst, gun, kind, hp = ev.T
    ok = (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    trader = z["b"][r]
    dealt = np.full_like(enemy, 999, dtype=int)
    mask = ok & (src == trader)
    np.minimum.at(dealt, (r[mask], dst[mask]), clock[mask] - z["t"][r[mask]])
    truth.update(
        open=detail["lead"] <= 64,
        hit=dealt <= 64,
        incoming=info["hits"] <= 64,
        first_contact=(truth["initiative"] + truth["pressure"]) > 0,
    )
    assert ((dealt > 64) | enemy).all()
    path = paths(z, lines, 1)
    back = paths(z, lines, -1)
    old = detail["extra"]
    order = c.rotate(enemy)
    r = np.arange(len(order))[:, None]
    current = features["duel"]

    def add(*parts):
        return np.concatenate([current, *parts], axis=2)

    variants = dict(
        current=current,
        heading=features["heading"],
        passive=features["passive"],
        path=add(path),
        history=add(old),
        reverse=add(back, old),
        wrong=add(path, old[r, order]),
        transfer=add(path, old),
    )
    return truth, variants, dealt


def estimate(pair, foes, truth, cv, stock, pool, team, net):
    r, b = np.nonzero(foes)
    x, cols = bu.shared({k: t[r, b] for k, t in pair.items()}, np.empty((len(r), 0)))
    y = np.column_stack([u[r, b] for u in truth.values()])
    out = ar.fit(x, cols, y, cv, r)
    raw = {task: {k: v[:, i] for k, v in out.items()} for i, task in enumerate(truth)}
    pooled = {"state": stock, "roselite": pool}
    for key, array in pair.items():
        live = foes[:, :, None] * array
        pooled[key] = np.c_[stock, live.max(1), live.sum(1) / 3]
    state, cols = bu.shared(pooled, np.empty((len(stock), 0)))
    labels = np.c_[np.column_stack(list(team.values())), np.eye(3)[net]]
    direct = ar.fit(state, cols, labels, cv, np.arange(len(stock)))
    team_pred = {task: {k: v[:, i] for k, v in direct.items()} for i, task in enumerate(team)}
    price = jo.table(cv, stock, net, team["win"], np.eye(3)[:, [0, 2]])
    for key, v in direct.items():
        q_ = v[:, -3:]
        team_pred["win"]["price_" + key] = (price * q_).sum(1) / q_.sum(1)
    team_pred["win"]["baseline"] = jo.table(cv, stock, np.zeros(len(net), int), team["win"], np.empty((1, 0)))[:, 0]
    return raw, team_pred


def pairs_report(rows, s, age, frame, z, foes, detail, raw, truth, dealt):
    r, b = np.nonzero(foes)
    blocked = detail["blocked"][r, b]
    seen = detail["had"][r, b]
    turned = detail["turned"][r, b]
    near = detail["err"][r, b] <= 20
    first = np.isin(r, np.unique(z["r"], return_index=True)[1])
    bands = dict(
        all=blocked | ~blocked,
        blocked=blocked,
        first=blocked & first,
        within20=blocked & near,
        hidden=blocked & ~seen,
        prior=blocked & seen,
    )
    for name, mask in bands.items():
        if mask.sum() < 30:
            continue
        sub = frame.iloc[r[mask]]
        for task, pred in raw.items():
            if name not in ("all", "blocked", "first") and task not in ("open", "hit"):
                continue
            val = truth[task][r[mask], b[mask]]
            prob = np.column_stack([q[mask] for q in pred.values()])
            cost = (prob - val[:, None]) ** 2
            main = list(pred).index("fused")
            gain = cost - cost[:, [main]]
            ci = c.intervals(sub, np.ones(len(sub)), gain)
            for i, key in enumerate(pred):
                if i == main:
                    continue
                rows.append(
                    dict(
                        split=s,
                        age=age,
                        scope=name,
                        task=task,
                        model="fused",
                        ref=key,
                        n=len(sub),
                        score=cost[:, main].mean(),
                        base=cost[:, i].mean(),
                        gain=gain[:, i].mean(),
                        series_low=ci["series_low"][i],
                        series_high=ci["series_high"][i],
                        positive=val.sum(),
                        observed=val.mean(),
                        forecast=prob[:, main].mean(),
                    )
                )
    if s != "strict":
        return
    rows0 = dict(
        turned=turned,
        clear_turn=turned & ~blocked,
        hidden_turn=turned & blocked,
        previous=turned & blocked & seen,
        never=turned & blocked & ~seen,
        aimed=blocked & (detail["err"][r, b] <= 12),
        steady=blocked & (detail["err"][r, b] <= 12) & ~turned,
        wide=blocked & ~near,
    )
    for name, mask in rows0.items():
        use = np.flatnonzero(mask)
        if len(use) < 2:
            continue
        y = np.column_stack([v[r[use], b[use]] for v in truth.values()])
        ci = (
            c.intervals(frame.iloc[r[use]], np.ones(len(use)), y)
            if frame.series.to_numpy()[r[use]].size > 1 and frame.series.iloc[r[use]].nunique() > 1
            else None
        )
        for i, task in enumerate(truth):
            success = y[:, i] > 0
            lead = detail["lead"] if task == "open" else dealt
            u = use[success]
            rows.append(
                dict(
                    split="observed",
                    age=age,
                    scope="all",
                    task=task,
                    model=name,
                    n=len(use),
                    positive=y[:, i].sum(),
                    observed=y[:, i].mean(),
                    forecast=raw[task]["transfer"][use].mean(),
                    lead=np.median(lead[r[u], b[u]]) / 64 if task in ("open", "hit") and len(u) else None,
                    series_low=ci["series_low"][i] if ci is not None else None,
                    series_high=ci["series_high"][i] if ci is not None else None,
                )
            )
    for task in ("open", "hit"):
        p = raw[task]["transfer"]
        for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
            use = np.flatnonzero(blocked & (p >= cut))
            order = use[np.argsort(-p[use])]
            first_ = np.lexsort((-p[order], z["t"][r[order]], z["r"][r[order]]))
            order = order[first_]
            use = order[np.unique(z["r"][r[order]], return_index=True)[1]]
            if len(use) < 8:
                continue
            yes = truth[task][r[use], b[use]]
            ci = c.intervals(frame.iloc[r[use]], np.ones(len(use)), yes[:, None])
            lead = detail["lead"] if task == "open" else dealt
            u = use[yes]
            rows.append(
                dict(
                    split="alert",
                    age=age,
                    scope="first",
                    task=task,
                    model="transfer",
                    cut=cut,
                    n=len(use),
                    observed=yes.mean(),
                    forecast=p[use].mean(),
                    positive=yes.sum(),
                    miss=(~yes).sum(),
                    lead=np.median(lead[r[u], b[u]]) / 64 if len(u) else None,
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )
    for tag, condition in dict(
        success=truth["hit"][r, b], failed=~truth["hit"][r, b], not_open=~truth["open"][r, b]
    ).items():
        candidates = np.flatnonzero(condition & blocked & turned)
        if len(candidates):
            p = raw["hit"]["transfer"]
            pick = candidates[p[candidates].argmax()]
            a = r[pick]
            h = b[pick]
            f = frame.iloc[a]
            print(
                "case",
                age,
                tag,
                f.pair,
                f["map"],
                f["round"],
                z["t"][a],
                "b rival",
                z["b"][a],
                h,
                "prior",
                seen[pick],
                "err gain",
                detail["err"][a, h].round(2),
                detail["gain"][a, h].round(2),
                "open hit",
                detail["lead"][a, h],
                dealt[a, h],
                "p",
                round(p[pick], 3),
            )


def evaluate(pack, dest):
    began = time.monotonic()
    d, events, records, pose, stats, items, start = pack
    frame, z, y, info, lines, stock, pool, enemy, lag, base, keep, end = positions(*pack)
    signals = trace(d, records, pose, start, end)
    detail = sequence(z, keep, lag, signals, lines, enemy)
    _, targets, _, timing = l.build(z, stock, pool, enemy, lag, base, info, y, lines, events)
    truth, variants, dealt = outcomes(z, events, info, detail, enemy, base, lag, lines, targets, timing)
    edge = shoulder(frame, z, enemy)
    variants["edge"] = np.concatenate([variants["current"], edge], axis=2)
    variants["fused"] = np.concatenate([variants["transfer"], edge], axis=2)
    rows = []
    for age in DT[1:]:
        ix = lag == age

        def cut(group, ix=ix):
            return {k: y[ix] for k, y in group.items()}

        study = frame.loc[ix].reset_index(drop=True)
        sub = cut(z)
        team = {k: targets[k][ix] for k in ("win", "initiative", "pressure", "dead128", "down")}
        print(
            "sample", age, len(study), enemy[ix].sum(), detail["blocked"][ix].sum(), round(time.monotonic() - began, 1)
        )
        for s, cv in ar.groups(d, dict(r=sub["r"], frame=study)):
            raw, pred = estimate(
                cut(variants), enemy[ix], cut(truth), cv, stock[ix], pool["ready"][ix], team, info["net"][ix]
            )
            pairs_report(rows, s, age, study, sub, enemy[ix], cut(detail), raw, cut(truth), dealt[ix])
            small = []
            for task, bank in pred.items():
                main = ["fused"] if task != "win" else ["price_fused", "baseline"]
                c.assess(small, sub, study, s, "team_" + task, team[task], bank, main)
            for row in small:
                row["age"] = age
            rows.extend(small)
            print(s, round(time.monotonic() - began, 1))
    result = pd.DataFrame(rows)
    assert not result.duplicated(["age", "split", "scope", "task", "model", "ref", "cut"]).any()
    result.to_csv(dest, index=False, float_format="%.9f")
    print(len(result), round(time.monotonic() - began, 1))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = q.trades()
    study(*pack, *scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()
