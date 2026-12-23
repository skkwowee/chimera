"""Fornacite. Forecast helper arrival before danger at 375 or 500 ms.

Keep the exact quiet Carminite population. A positive requires a helper's
first alignment at +24 or +32 ticks before rival aim on any helper,
rival damage, a trader turn, an opening, either focal death or round end.
Every clock enters the denominator, including races already resolved
by +16. Reverse aim at an alignment tie counts against the helper.
Geometry supplies spectator estimates only, never proof of perception.

Compare current motion with forecasts frozen 8 and 16 ticks earlier
and projected to the same future samples. Also average trajectories
including sustained, damped, faster and one-sided motion. Keep camera
fixed at each origin. A lane projection is a directional estimate using
four static rays and angular fit, with eye-path obstacles halting motion.
Compare current camera against rotated live helper aim. The compact
time model separates early and late line and aim changes and uses just
those geometry features. The race variant predicts survival to +16
and late arrival conditional on survival, multiplying both with all
features frozen at the query. Training alone sees future survival.

Average combines compact fits from the current, earlier and varied motion
hypotheses at equal weights. The bins model learns training-fold frequencies using projected approach
strength and prior early opportunities. Negative controls reverse velocity
or rotate aim. Series intervals hold predictions fixed, excluding search
and refit uncertainty. Two evaluations share one in-memory demo scan.
"""

import filecmp
import os
import time
from pathlib import Path

import carminiteview16 as k
import numpy as np
import pandas as pd
from carminiteview16 import a, ar, bu, c, j, m, p, q, s, v, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-fornaciteview.csv"
REPORT = q.OUT / "fornaciteview.csv"
TASKS = ("late", "threat", "ahead", "early_stop")


def project(frame, z, bank, r, b):
    full = bank[0]
    tick = z["step"][r]
    event = z["event"][r]
    hero = z["b"][r]
    slot = np.arange(10)
    live = full[tick, event, :, 5] > 0
    valid = live & (slot // 5 == hero[:, None] // 5) & (slot != hero[:, None])
    row, helper = np.nonzero(valid)
    rival = b[row]
    maps = frame["map"].to_numpy()[r[row]]
    # Reference times and two endpoint velocity multipliers.
    modes = dict(
        ago8=(1, 1, 1), ago16=(2, 1, 1), slow=(0, 0.65, 0.65), fast=(0, 1.25, 1.25), hold=(0, 0, 1), stop=(0, 1, 0)
    )
    result = {key: np.zeros((len(r), 4, 6), "f") for key in modes}
    for arena in frame["map"].unique():
        ix = np.flatnonzero(maps == arena)
        idx = row[ix]
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = q.rtcore_scene.EmbreeScene()
        mesh = q.TriangleMesh(scene, tri)

        def position(which, lag, ix=ix, idx=idx):
            return full[tick[idx] - lag, event[idx], which[ix]]

        def advance(base, delta, scene=scene):
            out = base.copy()
            eye = w.h.eye(base)
            out[:, :3] += delta * q.clear(scene, eye, eye + delta)[:, None]
            return out

        for key, (age, mul1, mul2) in modes.items():
            u = position(helper, age)
            vv = position(rival, age)
            first = w.h.face(u)
            second = w.h.face(vv)
            du = mul1 * (u[:, :3] - position(helper, age + 1)[:, :3])
            dv = mul2 * (vv[:, :3] - position(rival, age + 1)[:, :3])
            for t in range(1, 5):
                one = advance(u, (age + t) * du)
                two = advance(vv, (age + t) * dv)
                fwd = q.cast(scene, one, two).mean(1)
                back = q.cast(scene, two, one).mean(1)
                err = j.e.angles(one, two, first)
                rev = j.e.angles(two, one, second)
                pred = np.c_[
                    fwd,
                    (err < 5) & (fwd > 0),
                    np.exp(-err / 8) * fwd,
                    back,
                    (rev < 5) & (back > 0),
                    np.exp(-rev / 8) * back,
                ]
                np.maximum.at(result[key][:, t - 1], idx, pred)
        del mesh, scene, tri
    return result


def compact(path):
    # Late score emphasizes a new opportunity after an unthreatened start.
    fwd = path[:, :, 2]
    back = path[:, :, 5]
    early = fwd[:, :2].max(1)
    late = fwd[:, 2:].max(1)
    danger = back.max(1)
    new = np.maximum(0, late - early)
    early_line = path[:, :2, 0].max(1)
    late_line = path[:, 2:, 0].max(1)
    return np.c_[
        early,
        late,
        new,
        new * new,
        new * (1 - danger),
        danger,
        back[:, :2].max(1),
        early_line,
        late_line,
        np.maximum(0, late_line - early_line),
        path[:, :2, 1].max(1),
        path[:, 2:, 1].max(1),
        path[:, :, 4].max(1),
    ]


def make_tables(base, snap, projections, extra):
    current = projections["move"]
    earlier = (extra["ago8"] + extra["ago16"]) / 2
    history = (current + 2 * earlier) / 3
    mixed = (current + extra["slow"] + extra["fast"] + extra["hold"] + extra["stop"]) / 5
    combined = (mixed + history) / 2
    original = k.table_set(base, snap, projections)
    h = compact(history)
    blend = compact(combined)
    current_features = compact(current)
    tables = dict(
        still=original["still"],
        move=original["move"],
        before=original["earlier"],
        add_history=np.c_[original["move"], h],
        short=current_features,
        history=h,
        old=compact(earlier),
        mixed=compact(mixed),
        blend=blend,
        reverse=compact(projections["reverse"]),
        wrong=compact(projections["wrong"]),
        more=np.c_[original["move"], blend],
        direct=np.c_[current_features, h, compact(mixed)],
        ago8=compact(extra["ago8"]),
        ago16=compact(extra["ago16"]),
    )
    return tables, combined


def risk_bins(x):
    early = x[:, :2, 2].max(1)
    late = x[:, 2:, 2].max(1)
    high = x[:, :, 5].max(1)
    energy = late * (1 - early) * (1 - high)
    return np.searchsorted([0.005, 0.02, 0.06, 0.12, 0.25, 0.5], energy)


def frequency(y, demo, plan, bins):
    result = np.zeros_like(y)
    for train, test in zip(*plan, strict=True):
        fit = train[demo]
        denom = np.bincount(bins[fit], minlength=7)
        obs = y[fit]
        sums = np.stack([np.bincount(bins[fit], v, minlength=7) for v in obs.T], 1)
        rates = (sums + 30 * obs.mean(0)) / (denom[:, None] + 30)
        result[test[demo]] = rates[bins[test[demo]]]
    return result


def estimate(x, stats, demo, plan):
    result = np.zeros((len(demo), len(TASKS)))
    for train, test in zip(*plan, strict=True):
        rows = test[demo]
        if rows.any():
            result[rows] = s.transfer(x[rows], stats[train].sum(0)).clip(0, 1)
    return result


def compare(out, sub, split, y, raw, groups):
    compare = dict(
        move=["still", "before"],
        history=["move", "short", "old"],
        blend=["move", "short", "history", "mixed", "wrong", "reverse"],
        direct=["move", "short", "blend"],
        more=["move", "add_history"],
        add_history=["move"],
        bins=["move", "blend", "bins_current"],
        race_blend=["blend", "move", "race_move"],
        race_move=["move"],
        short=["move", "still", "wrong", "reverse"],
        mixed=["move", "short"],
        ago8=["move", "short"],
        ago16=["move", "short"],
        average=["move", "short", "history", "blend"],
    )
    losses = {key: (x - y) ** 2 for key, x in raw.items()}
    for scope, mask in groups.items():
        ids = np.flatnonzero(mask)
        diffs = []
        stats = []
        for name, alts in compare.items():
            for ref in alts:
                for i, task in enumerate(TASKS):
                    if task == "early_stop" or ((name.startswith("race") or name == "bins") and task != "late"):
                        continue
                    if scope != "all" and (task != "late" or ref not in ("move", "short", "wrong")):
                        continue
                    cost = losses[name][ids, i]
                    base = losses[ref][ids, i]
                    diffs.append(base - cost)
                    stats.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=name,
                            ref=ref,
                            n=len(ids),
                            score=cost.mean(),
                            base=base.mean(),
                            gain=diffs[-1].mean(),
                            positive=y[ids, i].sum(),
                            observed=y[ids, i].mean(),
                            forecast=raw[name][ids, i].mean(),
                        )
                    )
        ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), np.column_stack(diffs))
        for i, line in enumerate(stats):
            out.append(dict(**line, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def audit(out, sub, z, r, b, y, raw, meta, stop, credited):
    for name in ("move", "short", "blend", "direct", "mixed", "more", "history", "average", "bins", "race_blend"):
        pred = raw[name][:, 0]
        for cut in (0.025, 0.05, 0.075, 0.10, 0.15, 0.2):
            ids = np.flatnonzero(pred >= cut)
            if len(ids) < 8:
                continue
            ids = ids[np.lexsort((-pred[ids], z["t"][r[ids]], z["r"][r[ids]]))]
            ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
            if len(ids) < 8:
                continue
            yes = ids[y[ids, 0] == 1]
            ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), y[ids, 0:1])
            out.append(
                dict(
                    split="alert",
                    scope="first",
                    task="late",
                    model=name,
                    n=len(ids),
                    cut=cut,
                    positive=len(yes),
                    observed=len(yes) / len(ids),
                    forecast=pred[ids].mean(),
                    early=y[ids, 3].sum(),
                    any_ahead=y[ids, 2].sum(),
                    credited=credited[yes].sum(),
                    lead=np.median(meta["helper_time"][yes]) / 64 if len(yes) else None,
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )
    for name in ("blend", "history", "move", "direct", "bins"):
        for success in (True, False):
            ok = np.flatnonzero(y[:, 0] == success)
            i = ok[raw[name][ok, 0].argmax()]
            f = sub.iloc[i]
            print(
                "case",
                name,
                success,
                f.pair,
                f["map"],
                f["round"],
                z["t"][r[i]],
                "trader helper foe",
                z["b"][r[i]],
                meta["chosen"][i],
                b[i],
                "help danger stop",
                meta["helper_time"][i],
                meta["danger_time"][i],
                stop[i],
                "move short history blend direct bins",
                np.round([raw[key][i, 0] for key in ("move", "short", "history", "blend", "direct", "bins")], 3),
            )


def evaluate(pack, dest):
    start = time.monotonic()
    d, events = pack[:2]
    frame, z, bank, memory = m.prepare(*pack)
    _, times = m.transitions(z, events, bank)
    r, b, features, sets, clocks = m.inputs(frame, z, bank, memory, events)
    dt, cause = p.compete(z, events, r, b, times)
    data, support = v.align(frame, z, bank, events, r, b, features, sets)
    snap, projection, meta = k.paths(frame, z, bank, r, b, support)
    prior, harm = k.hits(z, events)
    use = sets["quiet_off"] & meta["valid"] & ~prior[r, b] & ~meta["threat"]
    ahead = meta["helper_time"]
    danger = np.minimum(meta["danger_time"], harm[r, b])
    meta["danger_time"] = danger
    first = (ahead < danger) & (ahead < dt) & (ahead <= 32)
    other = (danger <= ahead) & (danger < dt) & (danger <= 32)
    stopped = np.minimum(np.minimum(ahead, danger), dt) <= 16
    credited = first & (cause == 3) & (meta["chosen"] == support["killer"])
    y = np.c_[first & (ahead >= 24), other & (danger > 16), first, stopped][use].astype(float)
    assert not ((y[:, 0] > 0) & (y[:, 3] > 0)).any()
    silent = (clocks["shot"] > 16) & ~(
        (
            (support["shot"] <= 16) & (np.arange(10) // 5 == z["b"][r, None] // 5) & (np.arange(10) != z["b"][r, None])
        ).any(1)
    )
    groups = dict(
        all=np.ones(len(y), bool),
        first=sets["first"][use],
        silent=silent[use],
        closed=meta["closed"][use],
        multiple=sets["multiple_helpers"][use],
    )
    sub = frame.iloc[r[use]].reset_index(drop=True)
    out = []
    print("counts", len(y), y.sum(0), round(time.monotonic() - start, 1))
    extra = project(frame, z, bank, r, b)
    tables, combined = make_tables(data["present"], snap, projection, extra)
    _, ix, demo = np.unique(sub.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    idx = r[use][ix]
    plans = {}
    preds = {}
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        plan = cv[0][:, idx], cv[1][:, idx]
        assert np.array_equal(plan[1][:, demo], cv[1][:, r[use]])
        plans[split] = plan
        preds[split] = {}
    for name, tbl in tables.items():
        x = bu.shared({"inputs": tbl[use]}, np.empty((len(y), 0)))[0]
        stats = p.summarise(x, y, demo, groups["all"])
        if name in ("blend", "move"):
            valid = p.summarise(x, y, demo, y[:, 3] == 0)
        for split, plan in plans.items():
            raw = preds[split]
            raw[name] = estimate(x, stats, demo, plan)
            if name in ("blend", "move"):
                conditional = estimate(x, valid, demo, plan)
                raw["race_" + name] = conditional * (1 - raw[name][:, 3:4])
    for split, plan in plans.items():
        raw = preds[split]
        raw["average"] = (raw["short"] + raw["old"] + raw["mixed"]) / 3
        raw["bins"] = frequency(y, demo, plan, risk_bins(combined[use]))
        raw["bins_current"] = frequency(y, demo, plan, risk_bins(projection["move"][use]))
        compare(out, sub, split, y, raw, groups)
        print(
            split,
            round(time.monotonic() - start, 1),
            {k: round(float(((r[:, 0] - y[:, 0]) ** 2).mean()), 7) for k, r in raw.items()},
        )
        if split == "strict":
            audit(out, sub, z, r[use], b[use], y, raw, {k: t[use] for k, t in meta.items()}, dt[use], credited[use])
    result = pd.DataFrame(out)
    assert not result.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    result.to_csv(dest, index=False, float_format="%.9f")
    print(len(result), round(time.monotonic() - start, 1))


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
