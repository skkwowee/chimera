"""Wulfenite. Does movement bring a blocked rival into a helper's aim?

Development-only Vanadinite clocks. First audit existing new alignments
over the past 16 ticks. Next forecast at quiet readings where no live
helper is currently aligned and no teammate has damaged this rival in
32 ticks. A helper is any live ally other than the trader. A line is at
least one of four body rays clear through static geometry. Alignment
requires a line and under five degrees of aim error. Geometry supplies
spectator evidence only. No inference of visibility, hearing or intent.

Observe the first helper alignment 8 or 16 ticks ahead, strictly before
any Pyromorphite competing event. Break ties by smallest angular error,
then slot order. The frozen group qualifies at the new positions using
the old camera. Required means the new camera was needed at that bearing.
Use mixed endpoint ray casts to ask whether either player's movement
alone could account for opening the line. Mixed endpoints include stance.
Check whether that specific helper first kills the blocked rival through
tick 32 before a trader turn, trader opening or either player's other death.

Compare frozen camera and position with extrapolation of the last eight
ticks of movement or camera drift. Project motion only along a free eye
path. Controls freeze one player, use the preceding movement interval, reverse both velocities, or rotate
aim among live helpers. No projection sees subsequent poses. Separate
training folds estimate the frequencies of a rival-first death after
each future alignment category, then average these with predicted branch
probabilities. Direct per-label ridge uses Pyromorphite's 0.005 floor,
which can overstate rare probabilities. No threshold optimization.
Scores are on overlapping queries unless first per trade and rival.
Intervals resample series at fixed predictions. Two complete evaluations
share one in-memory read of the development demos.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import vanadinitevalue16 as v
from vanadinitevalue16 import a, ar, bu, c, j, m, p, q, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-wulfenitevalue.csv"
REPORT = q.OUT / "wulfenitevalue.csv"


def lanes(frame, z, bank, r, b, dt, sets, support):
    full = bank[0]
    tick = z["step"][r]
    trade = z["event"][r]
    hero = z["b"][r]
    helpers = np.arange(10)
    live = full[tick, trade, :, 5] > 0
    valid = live & (hero[:, None] // 5 == helpers // 5) & (hero[:, None] != helpers)
    row, slot = np.nonzero(valid)
    n = len(row)
    nxt = np.roll(slot, -1)
    nxt[row != np.roll(row, -1)] = slot[np.r_[True, row[1:] != row[:-1]]]

    def pose(step, actor):
        return full[tick[row] + step, trade[row], actor]

    u = pose(0, slot)
    foe = b[row]
    y = pose(0, foe)
    du = u[:, :3] - pose(-1, slot)[:, :3]
    dy = y[:, :3] - pose(-1, foe)[:, :3]
    camera = w.h.face(u)
    prev = w.h.face(pose(-1, slot))
    displaced = w.h.face(pose(0, nxt))
    fields = ("still", "move", "spin", "both", "reverse", "wrong", "helper", "opponent", "earlier")
    data = {k: np.zeros((n, 2, 4), "f") for k in fields}
    future = np.full((n, 2), 999.0)
    frozen = np.full((n, 2), 999.0)
    movement = np.zeros((n, 2), bool)
    start = np.zeros(n, bool)
    prior = np.zeros(n, bool)
    old = pose(-2, slot)
    former = pose(-2, foe)
    old_du = pose(-1, slot)[:, :3] - old[:, :3]
    old_dy = pose(-1, foe)[:, :3] - former[:, :3]
    old_camera = w.h.face(old)
    previous_error = j.e.angles(u, y, old_camera)
    moved = w.h.angle(camera, old_camera)
    current_error = j.e.angles(u, y, camera)
    index = frame["map"].to_numpy()[r[row]]
    for arena in frame["map"].unique():
        use = np.flatnonzero(index == arena)
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = q.rtcore_scene.EmbreeScene()
        mesh = q.TriangleMesh(scene, tri)
        one = u[use]
        two = y[use]
        face = camera[use]
        origin = q.cast(scene, one, two)
        start[use] = origin.any(1)
        was = q.cast(scene, old[use], former[use]).any(1)
        prior[use] = was
        # Prior trajectory with one endpoint allowed to change.
        movement[use, 0] = q.cast(scene, one, former[use]).any(1)
        movement[use, 1] = q.cast(scene, old[use], two).any(1)

        def advance(base, delta, scene=scene):
            out = base.copy()
            eyes = w.h.eye(out)
            free = q.clear(scene, eyes, eyes + delta)
            out[:, :3] += free[:, None] * delta
            return out

        def strength(rays, left, right, cam):
            angle = j.e.angles(left, right, cam)
            line = rays.mean(1)
            return np.c_[line, (angle < 5) & (line > 0), np.exp(-angle / 8) * line, np.exp(-angle / 8)]

        for t in (1, 2):
            # All inputs projected only from present and earlier samples.
            ahead = advance(one, t * du[use])
            target = advance(two, t * dy[use])
            back = advance(one, -t * du[use])
            retreat = advance(two, -t * dy[use])
            before = advance(one, t * old_du[use])
            before_target = advance(two, t * old_dy[use])
            view = c.unit(face + t * (face - prev[use]))
            rays = q.cast(scene, ahead, target)
            data["still"][use, t - 1] = strength(origin, one, two, face)
            data["move"][use, t - 1] = strength(rays, ahead, target, face)
            data["spin"][use, t - 1] = strength(origin, one, two, view)
            data["both"][use, t - 1] = strength(rays, ahead, target, view)
            data["reverse"][use, t - 1] = strength(q.cast(scene, back, retreat), back, retreat, face)
            data["earlier"][use, t - 1] = strength(q.cast(scene, before, before_target), before, before_target, face)
            data["wrong"][use, t - 1] = strength(rays, ahead, target, displaced[use])
            data["helper"][use, t - 1] = strength(q.cast(scene, ahead, two), ahead, two, face)
            data["opponent"][use, t - 1] = strength(q.cast(scene, one, target), one, target, face)
            # Subsequent replay poses and actual motion enter labels only.
            left = full[tick[row[use]] + t, trade[row[use]], slot[use]]
            right = full[tick[row[use]] + t, trade[row[use]], foe[use]]
            clear = q.cast(scene, left, right).any(1)
            risk = (left[:, 5] > 0) & (right[:, 5] > 0) & (dt[row[use]] > 8 * t) & clear
            err = j.e.angles(left, right, w.h.face(left))
            future[use, t - 1] = np.where(risk, err, 999)
            frozen[use, t - 1] = j.e.angles(left, right, face)
        del mesh, scene, tri
    assert np.array_equal(support["now"][row, slot], start & (current_error < 5))
    # Collapse each feature by strongest helper at that time.
    projected = {}
    for name, raw in data.items():
        best = np.zeros((len(r), 2, 4), "f")
        np.maximum.at(best, row, raw)
        projected[name] = best.reshape(len(r), -1)

    def pair(mask):
        out = np.zeros(len(r), bool)
        np.logical_or.at(out, row, mask)
        return out

    ok = support["now"][row, slot]
    first = sets["quiet_new"]
    fixed = pair(ok & (previous_error < 5))
    actual = pair(ok & ~prior)
    self_open = pair(ok & ~prior & movement[:, 0])
    rival_open = pair(ok & ~prior & movement[:, 1])
    sets.update(
        pre_aim=first & fixed,
        changed=first & ~fixed,
        small=first & pair(ok & (previous_error < 5) & (moved < 3)),
        crossing=first & actual,
        pre_cross=first & fixed & actual,
        moved_helper=first & self_open & ~rival_open,
        moved_foe=first & rival_open & ~self_open,
        either=first & self_open & rival_open,
        together=first & actual & ~self_open & ~rival_open,
        had_line=first & ~actual,
    )
    eta = np.where(future[:, 0] < 5, 8, np.where(future[:, 1] < 5, 16, 999))
    pos = (eta == 16).astype(int)
    ii = np.arange(n)
    best = np.lexsort((slot, future[ii, pos], eta, row))
    ix = best[np.unique(row[best], return_index=True)[1]]
    reached = ix[eta[ix] < 999]
    branch = np.zeros(len(r), int)
    branch[row[reached]] = 1 + (frozen[reached, pos[reached]] >= 5).astype(int)
    chosen = np.full(len(r), -1)
    chosen[row[reached]] = slot[reached]
    chosen_time = np.zeros(len(r), int)
    chosen_time[row[reached]] = eta[reached]
    detail = dict(
        row=row,
        slot=slot,
        old=previous_error,
        current=current_error,
        moved=moved,
        start=start,
        prior=prior,
        helper=movement[:, 0],
        foe=movement[:, 1],
        chosen=chosen,
        time=chosen_time,
        origin=pair(start),
        active=valid.any(1),
    )
    return projected, branch, detail


def descriptive(out, frame, z, r, b, sets, detail, support, dt, cause, branch):
    dead = cause == 3
    hero = z["b"][r]
    win = frame.win.to_numpy() == (hero < 5)
    ii = np.arange(len(r))
    killed = dead & (support["killer"] >= 0) & support["now"][ii, support["killer"]]
    quiet = sets["quiet_off"]
    reached = (branch > 0) & quiet
    sets.update(
        next_fixed=quiet & (branch == 1),
        next_turn=quiet & (branch == 2),
        next_none=quiet & (branch == 0),
        pre_first=sets["pre_aim"] & sets["first"],
    )
    names = (
        "quiet_new",
        "pre_aim",
        "pre_first",
        "changed",
        "small",
        "crossing",
        "pre_cross",
        "moved_helper",
        "moved_foe",
        "either",
        "together",
        "had_line",
        "next_fixed",
        "next_turn",
        "next_none",
    )
    for name in names:
        after = name.startswith("next_")
        keep = np.flatnonzero(sets[name])
        if not len(keep):
            continue
        credited = (dead & reached & (detail["chosen"] == support["killer"])) if after else killed
        stats = np.c_[dead, credited, cause == 2, cause == 1, win][keep]
        cov = (
            c.intervals(frame.iloc[keep], np.ones(len(keep)), stats) if frame.iloc[keep].series.nunique() > 1 else None
        )
        for i, key in enumerate(("rival", "same", "open", "turn", "win")):
            out.append(
                dict(
                    split="observed",
                    scope=name,
                    task=key,
                    model="replay",
                    n=len(keep),
                    positive=stats[:, i].sum(),
                    observed=stats[:, i].mean(),
                    series_low=cov["series_low"][i] if cov else None,
                    series_high=cov["series_high"][i] if cov else None,
                )
            )
    row = detail["row"]
    slot = detail["slot"]
    for name in ("pre_aim", "changed"):
        for success in (True, False):
            test = sets[name][row] & support["now"][row, slot]
            test &= dead[row] & (slot == support["killer"][row]) if success else (cause[row] == 2)
            keep = np.flatnonzero(test)
            if not len(keep):
                continue
            i = keep[np.argmin(detail["moved"][keep])] if name == "pre_aim" else keep[np.argmax(detail["moved"][keep])]
            k = row[i]
            f = frame.iloc[k]
            print(
                "past",
                name,
                success,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[k]],
                "trader helper foe",
                hero[k],
                slot[i],
                b[k],
                "old fixed err",
                round(detail["old"][i], 2),
                "current",
                round(detail["current"][i], 2),
                "camera delta",
                round(detail["moved"][i], 2),
                "prior helper-only foe-only",
                detail["prior"][i],
                detail["helper"][i],
                detail["foe"][i],
                "dt win",
                dt[k],
                int(win[k]),
            )


def stage(cv, r, idx, group, mask, truth, raw):
    # Prior shrinkage uses the training-fold death rate, with weight 20.
    state = np.c_[1 - truth[:, 0], truth[:, 1:3]]
    death = truth[:, 3]
    table = np.zeros((len(idx), 3, 2))
    for k in range(len(idx)):
        keep = mask & (group[r] == k)
        table[k, :, 0] = state[keep].sum(0)
        table[k, :, 1] = state[keep].T @ death[keep]
    rates = np.zeros_like(state, dtype=float)
    for train, test in zip(*cv, strict=True):
        counts = table[train[idx]].sum(0)
        prior = counts[:, 1].sum() / counts[:, 0].sum()
        rates[test[r]] = (counts[:, 1] + 20 * prior) / (counts[:, 0] + 20)
    result = {}
    for name in ("base", "move", "both"):
        pr = raw[name][:, 1:3].copy()
        pr /= pr.sum(1, keepdims=True).clip(1)
        value = raw[name].copy()
        value[:, 3] = (np.c_[1 - pr.sum(1), pr] * rates).sum(1)
        result["stage_" + name] = value
    return result


def compare(out, sub, y, raw, split, groups):
    costs = {k: (pred - y) ** 2 for k, pred in raw.items()}
    pairs = {
        "move": ["base", "still", "spin", "reverse", "wrong", "helper", "opponent", "earlier"],
        "both": ["move", "base"],
        "stage_move": ["move", "stage_base", "stage_both"],
    }
    for name, mask in groups.items():
        keep = np.flatnonzero(mask)
        rows = []
        diffs = []
        for model, alts in pairs.items():
            for alt in alts:
                for col, key in enumerate(("acquire", "fixed", "required", "rival", "same", "open")):
                    if model.startswith("stage") and key != "rival":
                        continue
                    if name != "all" and key not in ("acquire", "rival", "same"):
                        continue
                    score = costs[model][keep, col]
                    base = costs[alt][keep, col]
                    diffs.append(base - score)
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            task=key,
                            model=model,
                            ref=alt,
                            n=len(keep),
                            positive=y[keep, col].sum(),
                            observed=y[keep, col].mean(),
                            forecast=raw[model][keep, col].mean(),
                            score=score.mean(),
                            base=base.mean(),
                            gain=diffs[-1].mean(),
                        )
                    )
        ci = c.intervals(sub.iloc[keep], np.ones(len(keep)), np.column_stack(diffs))
        for i, line in enumerate(rows):
            out.append(dict(**line, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def alerts(out, sub, z, r, b, y, raw, mask, detail, dt):
    for name in ("base", "move", "both"):
        pred = raw[name][:, 0]
        for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
            ok = np.flatnonzero(mask & (pred >= cut))
            if len(ok) < 10:
                continue
            ids = ok[np.lexsort((-pred[ok], z["t"][r[ok]], z["r"][r[ok]]))]
            ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
            true = ids[y[ids, 0] == 1]
            ci = (
                c.intervals(sub.iloc[ids], np.ones(len(ids)), y[ids, 0:1])
                if sub.iloc[ids].series.nunique() > 1
                else None
            )
            out.append(
                dict(
                    split="alert",
                    scope="first",
                    task="acquire",
                    model=name,
                    n=len(ids),
                    cut=cut,
                    positive=len(true),
                    forecast=pred[ids].mean(),
                    observed=len(true) / len(ids),
                    same=y[ids, 4].sum(),
                    series_low=ci["series_low"][0] if ci else None,
                    series_high=ci["series_high"][0] if ci else None,
                    lead=np.median(detail["time"][true]) / 64 if len(true) else None,
                )
            )
    for branch in (1, 2):
        for success in (True, False):
            ids = np.flatnonzero(mask & (y[:, branch] == 1) & ((y[:, 4] == 1) == success))
            if not len(ids):
                continue
            k = ids[raw["move"][ids, 0].argmax()]
            f = sub.iloc[k]
            print(
                "forecast",
                branch,
                success,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[k]],
                "trader helper foe",
                z["b"][r[k]],
                detail["chosen"][k],
                b[k],
                "eta dt",
                detail["time"][k],
                dt[k],
                "base move",
                *[np.round(raw[tag][k, :4], 3) for tag in ("base", "move")],
            )


def evaluate(pack, dest):
    started = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, sets, _ = m.inputs(frame, z, bank, memory, events)
    dt, cause = p.compete(z, events, r, b, times)
    data, support = v.align(frame, z, bank, events, r, b, features, sets)
    projected, branch, detail = lanes(frame, z, bank, r, b, dt, sets, support)
    out = []
    sub = frame.iloc[r].reset_index(drop=True)
    descriptive(out, sub, z, r, b, sets, detail, support, dt, cause, branch)
    eligible = sets["quiet_off"]
    no_line = ~detail["origin"]
    helper_count = sets["multiple_helpers"]
    groups = dict(
        all=eligible,
        first=eligible & sets["first"],
        multiple=eligible & helper_count,
        closed=eligible & no_line & detail["active"],
        available=eligible & detail["active"],
        untouched=eligible & sets["untouched"],
    )
    dead = cause == 3
    same = dead & (branch > 0) & (detail["chosen"] == support["killer"])
    truth = np.c_[branch > 0, branch == 1, branch == 2, dead, same, cause == 2].astype(float)
    print("counts", truth[eligible].sum(0), round(time.monotonic() - started, 1))
    base = data["present"]
    tables = {"base": base, **{k: np.c_[base, value] for k, value in projected.items()}}
    tables["both"] = np.c_[tables["move"], projected["both"]]
    x, keys = bu.shared(tables, np.empty((len(r), 0)))
    _, idx, group = np.unique(frame.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    summary = p.summarise(x, truth, group[r], eligible)
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        assert np.array_equal(cv[0][:, idx][:, group], cv[0])
        raw = p.forecast(x, truth, summary, cv, r, idx, keys)
        raw.update(stage(cv, r, idx, group, eligible, truth, raw))
        compare(out, sub, truth, raw, split, groups)
        print(
            split,
            round(time.monotonic() - started, 1),
            {k: round(float(((v[eligible, 0] - truth[eligible, 0]) ** 2).mean()), 7) for k, v in raw.items()},
        )
        if split == "strict":
            alerts(out, sub, z, r, b, truth, raw, eligible, detail, dt)
    result = pd.DataFrame(out)
    assert not result.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    result.to_csv(dest, index=False, float_format="%.9f")
    print(len(result), round(time.monotonic() - started, 1))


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
