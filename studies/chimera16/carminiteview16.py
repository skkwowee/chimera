"""Carminite. Can we forecast a helper lining up before the rival threatens?

Development only. Retain Wulfenite blocked trader-rival readings with a
living helper, no helper currently aligned, no teammate damage to that
rival or firearm damage by that rival to the trader's side in the last
32 ticks. Also exclude current reverse aim on any helper. A helper is any
other living teammate. Alignment is under five degrees with a static
body ray clear. Geometry is spectator evidence, not perception.

Race from this state for 32 ticks. The first helper to align must precede
all rival alignments against any helper, actual firearm damage from the
rival to anyone on the trader's team, and Pyromorphite's competing trader
turn, opening, trader or rival death and round end. Sample alignment every
eight ticks. Danger wins simultaneous alignments. Pyromorphite stops take
priority on ties. The late endpoint requires a helper-first alignment at
24 or 32 ticks. Its denominator is the full eligible population, with
earlier resolutions counted as negatives. Observed win rates describe
the trader's side and are not causal. After removes simultaneous arrivals
from danger-first rows. Later threat counts risk before the stop. Credited requires that same
helper to kill the rival first before the competing trader event through
32 ticks. First restricts to a trade and rival's first blocked reading.

Project both teams using velocities from the last eight ticks, testing
frozen camera and extrapolated aim. Compare shorter paths, static inputs,
earlier and reversed motion, rotated helper camera, and unilateral views.
Only training folds supply coefficients and class prices. Clip direct
probabilities to [0,1] without a positive floor. Average training-only
rival death rates by whether helpers or danger arrive first to obtain
the staged forecast. Series intervals hold predictions fixed. Overlap
and model search limit inference. Two fits share one in-memory scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import stolziteview16 as s
from stolziteview16 import a, ar, bu, c, m, p, q, v
from vanadinitevalue16 import j, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-carminiteview.csv"
REPORT = q.OUT / "carminiteview.csv"
NAMES = ("ahead", "danger", "late", "early", "rival", "credited")


def hits(z, events):
    ids, ev = c.window(events, z["r"], z["t"] - 32, 64)
    _, tick, src, dst, gun, kind, hp = ev.T
    dt = tick - z["t"][ids]
    ok = (
        (src >= 0)
        & (dst >= 0)
        & (gun == 1)
        & (kind == 0)
        & (hp > 0)
        & (dst // 5 == z["b"][ids] // 5)
        & (src // 5 != dst // 5)
    )
    previous = np.zeros((len(z["r"]), 10), bool)
    take = ok & (dt <= 0)
    previous[ids[take], src[take]] = True
    danger = np.full((len(z["r"]), 10), 999)
    take = ok & (dt > 0)
    np.minimum.at(danger, (ids[take], src[take]), dt[take])
    return previous, danger


def paths(frame, z, bank, r, b, support):
    full = bank[0]
    step = z["step"][r]
    event = z["event"][r]
    hero = z["b"][r]
    slot = np.arange(10)
    valid = (slot // 5 == hero[:, None] // 5) & (slot != hero[:, None]) & (full[step, event, :, 5] > 0)
    row, h = np.nonzero(valid)
    opp = b[row]
    nxt = np.roll(h, -1)
    nxt[row != np.roll(row, -1)] = h[np.r_[True, row[1:] != row[:-1]]]
    start = step[row]
    trade = event[row]

    def get(t, idx):
        return full[start + t, trade, idx]

    u, vv = get(0, h), get(0, opp)
    u0, v0 = get(-1, h), get(-1, opp)
    du = u[:, :3] - u0[:, :3]
    dv = vv[:, :3] - v0[:, :3]
    earlier_u = u0[:, :3] - get(-2, h)[:, :3]
    earlier_v = v0[:, :3] - get(-2, opp)[:, :3]
    left, right = w.h.face(u), w.h.face(vv)
    alternate = w.h.face(get(0, nxt))
    delta_u = left - w.h.face(u0)
    delta_v = right - w.h.face(v0)
    n = len(row)
    mask = np.zeros((n, 5, 2), bool)
    angles = np.full((n, 5), 999.0)
    projected = {k: np.zeros((n, 4, 6), "f") for k in ("move", "drift", "reverse", "earlier", "wrong")}
    now = np.zeros((n, 6), "f")
    arena = frame["map"].to_numpy()[r[row]]
    for name in frame["map"].unique():
        ix = np.flatnonzero(arena == name)
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = q.rtcore_scene.EmbreeScene()
        mesh = q.TriangleMesh(scene, tri)

        def advance(base, delta, scene=scene):
            x = base.copy()
            eye = w.h.eye(base)
            free = q.clear(scene, eye, eye + delta)
            x[:, :3] += delta * free[:, None]
            return x

        def rays(one, two, scene=scene):
            return q.cast(scene, one, two).mean(1), q.cast(scene, two, one).mean(1)

        def measure(one, two, cam, other, lines):
            fwd, back = lines
            err = j.e.angles(one, two, cam)
            rev = j.e.angles(two, one, other)
            return np.c_[
                fwd,
                (err < 5) & (fwd > 0),
                np.exp(-err / 8) * fwd,
                back,
                (rev < 5) & (back > 0),
                np.exp(-rev / 8) * back,
            ]

        actor = u[ix]
        foe = vv[ix]
        ca, cb = left[ix], right[ix]
        now[ix] = measure(actor, foe, ca, cb, rays(actor, foe))
        mask[ix, 0] = now[ix][:, [1, 4]] > 0
        for t in range(1, 5):
            # Forecast only from poses through the current query.
            one = advance(actor, t * du[ix])
            two = advance(foe, t * dv[ix])
            view = rays(one, two)
            projected["move"][ix, t - 1] = measure(one, two, ca, cb, view)
            projected["wrong"][ix, t - 1] = measure(one, two, alternate[ix], cb, view)
            projected["drift"][ix, t - 1] = measure(
                one, two, c.unit(ca + t * delta_u[ix]), c.unit(cb + t * delta_v[ix]), view
            )
            for key, x, y in (("reverse", -du[ix], -dv[ix]), ("earlier", earlier_u[ix], earlier_v[ix])):
                a1 = advance(actor, t * x)
                b1 = advance(foe, t * y)
                projected[key][ix, t - 1] = measure(a1, b1, ca, cb, rays(a1, b1))
            # Observations after the anchor are used only to define targets.
            a1 = full[start[ix] + t, trade[ix], h[ix]]
            b1 = full[start[ix] + t, trade[ix], opp[ix]]
            fwd, back = rays(a1, b1)
            active = (a1[:, 5] > 0) & (b1[:, 5] > 0)
            err = j.e.angles(a1, b1, w.h.face(a1))
            rev = j.e.angles(b1, a1, w.h.face(b1))
            mask[ix, t, 0] = active & (err < 5) & (fwd > 0)
            mask[ix, t, 1] = active & (rev < 5) & (back > 0)
            angles[ix, t] = err
        del mesh, scene, tri
    assert np.array_equal(mask[:, 0, 0], support["now"][row, h])

    def reduce(x):
        out = np.zeros((len(r), *x.shape[1:]), x.dtype)
        np.maximum.at(out, row, x)
        return out

    snap = reduce(now)
    clock = np.arange(1, 5) * 8
    times = np.where(mask[:, 1:], clock[None, :, None], 999).min(1)
    arrival = np.full((len(r), 2), 999)
    np.minimum.at(arrival, row, times)
    chosen = np.full(len(r), -1)
    first = np.flatnonzero((times[:, 0] < 999) & (times[:, 0] == arrival[row, 0]))
    selected = first[np.lexsort((h[first], angles[first, times[first, 0] // 8], row[first]))]
    best = selected[np.unique(row[selected], return_index=True)[1]]
    chosen[row[best]] = h[best]
    meta = dict(
        valid=valid.any(1),
        closed=~reduce((now[:, 0] > 0) | (now[:, 3] > 0)),
        threat=reduce(mask[:, 0, 1]),
        chosen=chosen,
        helper_time=arrival[:, 0],
        danger_time=arrival[:, 1],
    )
    paths = {k: reduce(x) for k, x in projected.items()}
    return snap, paths, meta


def table_set(x, snap, paths):
    baseline = np.c_[x, snap]

    def flatten(name, samples=4, side=slice(None)):
        return paths[name][:, :samples, side].reshape(len(x), -1)

    moves = flatten("move")
    return dict(
        still=baseline,
        move=np.c_[baseline, moves],
        short=np.c_[baseline, flatten("move", 2)],
        one=np.c_[baseline, flatten("move", 1)],
        drift=np.c_[baseline, moves, flatten("drift")],
        reverse=np.c_[baseline, flatten("reverse")],
        earlier=np.c_[baseline, flatten("earlier")],
        wrong=np.c_[baseline, flatten("wrong")],
        friendly=np.c_[baseline, flatten("move", 4, slice(0, 3))],
        enemy=np.c_[baseline, flatten("move", 4, slice(3, 6))],
    )


def estimate(x, moments, demo, plan):
    result = np.zeros((len(x), len(NAMES)))
    for train, test in zip(*plan, strict=True):
        keep = test[demo]
        if keep.any():
            result[keep] = s.transfer(x[keep], moments[train].sum(0)).clip(0, 1)
    return result


def stage(raw, y, demo, plan):
    rates = np.zeros((len(y), 3))
    for train, test in zip(*plan, strict=True):
        truth = y[train[demo]]
        kind = np.c_[truth[:, :2], 1 - truth[:, :2].sum(1)]
        ref = truth[:, 4]
        rates[test[demo]] = (kind.T @ ref + 20 * ref.mean()) / (kind.sum(0) + 20)
    for name in ("still", "move", "drift"):
        pred = raw[name].copy()
        risk = pred[:, :2].copy()
        risk /= risk.sum(1, keepdims=True).clip(1)
        pred[:, 4] = (np.c_[risk, 1 - risk.sum(1)] * rates).sum(1)
        raw["stage_" + name] = pred


def compare(out, sub, y, raw, split, groups):
    costs = {k: (a - y) ** 2 for k, a in raw.items()}
    compare = {
        "move": ["still", "short", "one", "reverse", "earlier", "wrong", "friendly", "enemy"],
        "drift": ["move", "still"],
        "stage_move": ["move", "stage_still", "stage_drift"],
    }
    for name, mask in groups.items():
        ix = np.flatnonzero(mask)
        rows = []
        gaps = []
        for model, refs in compare.items():
            for ref in refs:
                for i, task in enumerate(NAMES):
                    if model.startswith("stage") and task != "rival":
                        continue
                    if name != "all" and task not in ("ahead", "danger", "late", "rival"):
                        continue
                    if name != "all" and ref not in ("still", "short", "wrong", "move", "stage_still"):
                        continue
                    score = costs[model][ix, i]
                    base = costs[ref][ix, i]
                    gaps.append(base - score)
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(ix),
                            positive=y[ix, i].sum(),
                            observed=y[ix, i].mean(),
                            forecast=raw[model][ix, i].mean(),
                            score=score.mean(),
                            base=base.mean(),
                            gain=gaps[-1].mean(),
                        )
                    )
        ci = c.intervals(sub.iloc[ix], np.ones(len(ix)), np.column_stack(gaps))
        for i, line in enumerate(rows):
            out.append(dict(**line, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def alerts(out, sub, z, r, b, y, raw, meta, dt):
    for model in ("move", "drift", "still"):
        for i, key in enumerate(NAMES[:3]):
            pred = raw[model][:, i]
            for cut in (0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
                ok = np.flatnonzero(pred >= cut)
                if len(ok) < 10:
                    continue
                ids = ok[np.lexsort((-pred[ok], z["t"][r[ok]], z["r"][r[ok]]))]
                ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
                if len(ids) < 8:
                    continue
                yes = ids[y[ids, i] == 1]
                band = c.intervals(sub.iloc[ids], np.ones(len(ids)), y[ids, i, None])
                clock = meta["danger_time"] if i == 1 else meta["helper_time"]
                out.append(
                    dict(
                        split="alert",
                        scope="first",
                        task=key,
                        model=model,
                        n=len(ids),
                        positive=len(yes),
                        observed=len(yes) / len(ids),
                        forecast=pred[ids].mean(),
                        cut=cut,
                        rival=y[ids, 4].sum(),
                        credited=y[ids, 5].sum(),
                        lead=np.median(clock[yes]) / 64 if len(yes) else None,
                        series_low=band["series_low"][0],
                        series_high=band["series_high"][0],
                    )
                )
    for key, i in (("ahead", 0), ("danger", 1), ("late", 2), ("credited", 5)):
        for success in (True, False):
            allowed = y[:, i] == success
            if i == 5 and not success:
                allowed &= y[:, 0] > 0
            ok = np.flatnonzero(allowed)
            if not len(ok):
                continue
            k = ok[raw["move"][ok, i].argmax()]
            f = sub.iloc[k]
            print(
                "case",
                key,
                success,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[k]],
                "trader helper foe",
                z["b"][r[k]],
                meta["chosen"][k],
                b[k],
                "arrival danger stop",
                meta["helper_time"][k],
                meta["danger_time"][k],
                dt[k],
                "labels",
                y[k].astype(int),
                "still move",
                round(raw["still"][k, i], 3),
                round(raw["move"][k, i], 3),
            )


def observed(out, frame, groups, y, win, cause, meta, stop):
    help_time = meta["helper_time"]
    threat = meta["danger_time"]
    ties = (help_time == threat) & (threat < stop) & (threat <= 32)
    ahead = y[:, 0] > 0
    first = y[:, 1] > 0
    scopes = dict(
        ahead=ahead,
        danger=first,
        tied=ties,
        late=y[:, 2] > 0,
        early=y[:, 3] > 0,
        after=first & ~ties,
        neither=~(ahead | first),
        first_ahead=ahead & groups["first"],
        first_danger=first & groups["first"],
    )
    after = (threat > help_time) & (threat <= 32) & (threat < stop)
    for key, take in scopes.items():
        ids = np.flatnonzero(take)
        if not len(ids):
            continue
        stats = np.c_[win, cause == 2, cause == 4, cause == 3, y[:, 5], after][ids]
        ci = c.intervals(frame.iloc[ids], np.ones(len(ids)), stats) if frame.iloc[ids].series.nunique() > 1 else None
        for i, label in enumerate(("win", "opening", "trader", "rival", "credited", "later_threat")):
            out.append(
                dict(
                    split="observed",
                    scope=key,
                    task=label,
                    model="replay",
                    n=len(ids),
                    positive=stats[:, i].sum(),
                    observed=stats[:, i].mean(),
                    series_low=ci["series_low"][i] if ci else None,
                    series_high=ci["series_high"][i] if ci else None,
                )
            )


def evaluate(pack, dest):
    started = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, sets, clocks = m.inputs(frame, z, bank, memory, events)
    dt, cause = p.compete(z, events, r, b, times)
    data, support = v.align(frame, z, bank, events, r, b, features, sets)
    snap, projected, meta = paths(frame, z, bank, r, b, support)
    previous, damage = hits(z, events)
    use = sets["quiet_off"] & meta["valid"] & ~previous[r, b] & ~meta["threat"]
    silent = (clocks["shot"] > 16) & ~(
        (
            (support["shot"] <= 16) & (np.arange(10) // 5 == z["b"][r, None] // 5) & (np.arange(10) != z["b"][r, None])
        ).any(1)
    )
    groups = dict(
        all=np.ones(use.sum(), bool),
        first=sets["first"][use],
        closed=meta["closed"][use],
        silent=silent[use],
        multiple=sets["multiple_helpers"][use],
    )
    ahead = meta["helper_time"]
    danger = np.minimum(meta["danger_time"], damage[r, b])
    meta["danger_time"] = danger
    help_first = (ahead < danger) & (ahead < dt) & (ahead <= 32)
    danger_first = (danger <= ahead) & (danger < dt) & (danger <= 32)
    rival = cause == 3
    credited = rival & help_first & (meta["chosen"] == support["killer"])
    y = np.c_[help_first, danger_first, help_first & (ahead >= 24), help_first & (ahead <= 16), rival, credited][
        use
    ].astype(float)
    assert not (help_first & danger_first).any()
    out = []
    sub = frame.iloc[r[use]].reset_index(drop=True)
    win = sub.win.to_numpy() == (z["b"][r[use]] < 5)
    observed(out, sub, groups, y, win, cause[use], {k: t[use] for k, t in meta.items()}, dt[use])
    print("counts", len(y), y.sum(0), round(time.monotonic() - started, 1))
    _, ix, demo = np.unique(sub.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    idx = r[use][ix]
    raw = {}
    plans = {}
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        plan = cv[0][:, idx], cv[1][:, idx]
        assert np.array_equal(plan[1][:, demo], cv[1][:, r[use]])
        plans[split] = plan
        raw[split] = {}
    for name, table in table_set(data["present"], snap, projected).items():
        x = bu.shared({"inputs": table[use]}, np.empty((len(y), 0)))[0]
        moments = p.summarise(x, y, demo, groups["all"])
        for split, plan in plans.items():
            raw[split][name] = estimate(x, moments, demo, plan)
    for split, plan in plans.items():
        preds = raw[split]
        stage(preds, y, demo, plan)
        compare(out, sub, y, preds, split, groups)
        print(
            split,
            round(time.monotonic() - started, 1),
            {k: round(float(((p[:, 0] - y[:, 0]) ** 2).mean()), 6) for k, p in preds.items()},
        )
        if split == "strict":
            alerts(out, sub, z, r[use], b[use], y, preds, {k: t[use] for k, t in meta.items()}, dt[use])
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
