"""Raspite. Can imminent braking improve quiet helper arrival forecasts?

Development only. Use Fornacite's complete quiet risk set and competing
events. A late arrival requires the first aligned helper to beat danger
and other stopping events at +24 or +32 ticks. Earlier resolutions are
negative cases. Project geometry through four 8-tick samples using
current velocities, halting one side, or halting both. These spectator
estimates do not establish what a player perceived or intended.

Forecast braking on all moving players at these trade clocks, once per
trade clock and player. First moving retains each trade-slot's first
moving observation. Selected and opponent count player-pair readings.
Movement requires 12 horizontal units over 8 ticks.
A brake means at most half that distance next interval with the player
and round still active. Include intervening deaths as negatives. Compare
speed alone with speed changes and steering, then pose and recent shot
timing. The selected helper has the smallest projected angular error at
+24 ticks under unconstrained motion, chosen entirely from the prefix.
Only held-fold brake probabilities mix the four geometry forecasts.
Weight the helper side by this helper's probability and the rival side
by its own, as independent approximations. Holding all helpers when
one brakes is a simplification. Stationary players get zero brake weight.

Use the same trained compact current-motion coefficients on each
hypothetical path. Compare uniform training base rates, rotated live
helpers, earlier movement, and separately fitting the brake-related
geometry. Intervals resample series without refitting. Two complete
evaluations share a single in-memory development demo scan.
"""

import filecmp
import os
import time
from pathlib import Path

import fornaciteview16 as f
import numpy as np
import pandas as pd
from fornaciteview16 import a, ar, bu, c, j, k, m, p, q, s, v, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-raspiteview.csv"
REPORT = q.OUT / "raspiteview.csv"


def players(z, bank, events, r, b):
    full = bank[0]
    tick = z["step"]
    event = z["event"]
    pose = full[tick, event]
    old = full[tick - 1, event]
    future = full[tick + 1, event]
    delta = pose[:, :, :3] - old[:, :, :3]
    prior = old[:, :, :3] - full[tick - 2, event, :, :3]
    back = full[tick - 2, event, :, :3] - full[tick - 3, event, :, :3]

    def speed(d):
        return np.linalg.norm(d[:, :, :2], axis=2)

    now = speed(delta)
    earlier = speed(prior)
    after = speed(future[:, :, :3] - pose[:, :, :3])
    live = pose[:, :, 5] > 0
    valid = live & (now >= 12)
    target = (after <= 0.5 * now) & (future[:, :, 5] > 0) & (z["t"][:, None] + 8 < z["end"][:, None])
    cam = w.h.face(pose)
    angle = w.h.angle(cam, w.h.face(old))
    decay = (earlier - now) / 20
    drift = (speed(back) - earlier) / 20
    align = (c.unit(delta) * c.unit(prior)).sum(-1)
    heading = (c.unit(delta) * cam).sum(-1)
    fired = m.emissions(z, events)[0]
    table = np.stack(
        [
            now / 30,
            (now / 30) ** 2,
            now > 26,
            earlier / 30,
            decay.clip(0, 2),
            drift.clip(-2, 2),
            decay * drift,
            align,
            heading,
            abs(heading),
            speed(delta - prior) / 30,
            np.minimum(angle, 60) / 30,
            angle > 6,
            np.exp(-fired / 10),
            fired < 6,
            pose[:, :, 10],
            pose[:, :, 11],
            pose[:, :, 13],
            pose[:, :, 5] / 100,
            (old[:, :, 5] - pose[:, :, 5]) / 100,
            np.abs(delta[:, :, 2]) / 20,
            np.arange(10)[None, :] == z["b"][:, None],
        ],
        2,
    ).astype(float)
    # Angular ranking is only for picking a focal helper, never a target label.
    hero = z["b"][r]
    slot = np.arange(10)
    possible = live[r] & (hero[:, None] // 5 == slot // 5) & (slot != hero[:, None])
    trial = pose.copy()
    trial[:, :, :3] += 3 * delta
    predicted = j.e.angles(trial[r], trial[r, b, None], cam[r])
    choice = np.where(possible, predicted, 9999).argmin(1)
    ids = np.arange(len(r))
    assert possible[ids, choice].all()
    rotated = c.rotate(possible)[ids, choice]
    return table, valid, target, choice, rotated, now, after


def brakes(frame, z, r, b, plan, idx, demo, table, valid, y, choice, rotated):
    used = np.zeros(len(frame), bool)
    used[r] = True
    rr, slot = np.nonzero(valid & used[:, None])
    groups = frame.groupby(["series", "demo"]).ngroup().to_numpy()
    lookup = np.full(groups.max() + 1, -1)
    lookup[groups[idx]] = np.arange(len(idx))
    assert np.array_equal(lookup[groups[r]], demo)
    d = lookup[groups[rr]]
    assert (d >= 0).all()
    target = y[rr, slot, None].astype(float)
    tags = {"speed": 3, "steer": 12, "pose": table.shape[2]}
    clocks = {key: np.zeros_like(y, float) for key in ("prior", *tags)}
    for key, n in tags.items():
        x = table[rr, slot, :n]
        moments = p.summarise(x, target, d, np.ones(len(x), bool))
        for train, test in zip(*plan, strict=True):
            keep = test[d]
            if not keep.any():
                continue
            stats = moments[train[: len(moments)]].sum(0)
            pred = s.transfer(x[keep], stats).clip(0, 1)
            clocks[key][rr[keep], slot[keep]] = pred[:, 0]
            clocks["prior"][rr[keep], slot[keep]] = stats[0, -1] / stats[0, 0]
    return clocks, rr, slot


def forecasts(tables, paths, snap, truth, demo, plan, brake, r, b, choice, rotated):
    # No learned brake score becomes an input to another training row.
    raw = {}
    variants = dict(
        hold=f.compact(paths["hold"]),
        stop=f.compact(paths["stop"]),
        still=f.compact(np.repeat(snap[:, None, :], 4, axis=1)),
    )
    for tag, x in tables.items():
        x = bu.shared({"inputs": x}, np.empty((len(x), 0)))[0]
        stats = p.summarise(x, truth, demo, np.ones(len(x), bool))
        raw[tag] = f.estimate(x, stats, demo, plan)
        if tag == "short":
            for alt, val in variants.items():
                assert x.shape == val.shape
                raw[alt] = f.estimate(val.astype(float), stats, demo, plan)
    raw["average"] = (raw["short"] + raw["mixed"] + raw["old"]) / 3

    def mixture(h, opp):
        ph, po = h[:, None], opp[:, None]
        return (
            (1 - ph) * (1 - po) * raw["short"]
            + ph * (1 - po) * raw["hold"]
            + po * (1 - ph) * raw["stop"]
            + po * ph * raw["still"]
        )

    for key, score in brake.items():
        raw[key] = mixture(score[r, choice], score[r, b])
    model = brake["pose"]
    h = model[r, choice]
    foe = model[r, b]
    raw["wrong"] = mixture(model[r, rotated], foe)
    raw["helper"] = mixture(h, np.zeros_like(foe))
    raw["rival"] = mixture(np.zeros_like(h), foe)
    raw["ensemble"] = (raw["pose"] + raw["mixed"] + raw["old"]) / 3
    return raw


def score_brakes(out, frame, split, truth, clocks, rows, slots, scope):
    table = frame.iloc[rows]
    y = truth[rows, slots]
    values = {key: a[rows, slots] for key, a in clocks.items()}
    for model, ref in (("pose", "prior"), ("pose", "speed"), ("pose", "steer"), ("steer", "speed")):
        cost = (values[model] - y) ** 2
        base = (values[ref] - y) ** 2
        ci = c.intervals(table, np.ones(len(y)), (base - cost)[:, None])
        out.append(
            dict(
                split=split,
                scope=scope,
                task="brake",
                model=model,
                ref=ref,
                n=len(y),
                positive=y.sum(),
                observed=y.mean(),
                forecast=values[model].mean(),
                score=cost.mean(),
                base=base.mean(),
                gain=(base - cost).mean(),
                series_low=ci["series_low"][0],
                series_high=ci["series_high"][0],
            )
        )


def compare(out, sub, split, groups, truth, raw):
    compare = {
        "pose": ["short", "prior", "wrong", "speed", "steer", "helper", "rival", "move", "average"],
        "ensemble": ["average", "move", "short", "pose"],
        "refit": ["short", "pose", "average"],
        "helper": ["short"],
        "rival": ["short"],
        "prior": ["short"],
    }
    losses = {name: (pred - truth) ** 2 for name, pred in raw.items()}
    for scope, mask in groups.items():
        ids = np.flatnonzero(mask)
        lines = []
        diffs = []
        for name, refs in compare.items():
            for ref in refs:
                if scope != "all" and (name, ref) not in (
                    ("pose", "short"),
                    ("pose", "prior"),
                    ("pose", "wrong"),
                    ("ensemble", "average"),
                    ("refit", "average"),
                ):
                    continue
                for col, task in enumerate(f.TASKS[:3]):
                    if task == "threat" and scope != "all":
                        continue
                    cost = losses[name][ids, col]
                    base = losses[ref][ids, col]
                    diffs.append(base - cost)
                    lines.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=name,
                            ref=ref,
                            n=len(ids),
                            positive=truth[ids, col].sum(),
                            observed=truth[ids, col].mean(),
                            forecast=raw[name][ids, col].mean(),
                            score=cost.mean(),
                            base=base.mean(),
                            gain=diffs[-1].mean(),
                        )
                    )
        ci = c.intervals(sub.iloc[ids], np.ones(len(ids)), np.column_stack(diffs))
        for i, line in enumerate(lines):
            out.append(dict(**line, series_low=ci["series_low"][i], series_high=ci["series_high"][i]))


def audit(out, sub, z, r, b, choice, truth, raw, brake, target, valid, now, after, meta):
    for key in ("short", "pose", "average", "ensemble", "refit"):
        for cut in (0.025, 0.05, 0.10, 0.15, 0.20):
            pred = raw[key][:, 0]
            ids = np.flatnonzero(pred >= cut)
            if len(ids) < 8:
                continue
            ids = ids[np.lexsort((-pred[ids], z["t"][r[ids]], z["r"][r[ids]]))]
            ids = ids[np.unique(z["r"][r[ids]], return_index=True)[1]]
            if len(ids) < 8:
                continue
            yes = ids[truth[ids, 0] == 1]
            band = c.intervals(sub.iloc[ids], np.ones(len(ids)), truth[ids, 0:1])
            out.append(
                dict(
                    split="alert",
                    scope="first",
                    task="late",
                    model=key,
                    cut=cut,
                    n=len(ids),
                    positive=len(yes),
                    forecast=pred[ids].mean(),
                    observed=len(yes) / len(ids),
                    series_low=band["series_low"][0],
                    series_high=band["series_high"][0],
                    lead=np.median(meta["helper_time"][yes]) / 64 if len(yes) else None,
                )
            )
    for role, source in (("helper", choice), ("rival", b)):
        prob = brake["pose"][r, source]
        actual = target[r, source]
        for cut in (0.2, 0.4, 0.6):
            take = valid[r, source] & (prob >= cut)
            ids = np.flatnonzero(take)
            if len(ids) < 10:
                continue
            out.append(
                dict(
                    split="observed",
                    scope=role,
                    task="brake",
                    model="pose",
                    n=len(ids),
                    cut=cut,
                    positive=actual[ids].sum(),
                    observed=actual[ids].mean(),
                    forecast=prob[ids].mean(),
                    late=truth[ids, 0].sum(),
                    ahead=truth[ids, 2].sum(),
                )
            )
        for success in (True, False):
            ok = np.flatnonzero(valid[r, source] & (actual == success))
            delta = raw["short"][ok, 0] - raw["pose"][ok, 0]
            i = ok[delta.argmax()]
            d = sub.iloc[i]
            print(
                "case",
                role,
                success,
                d.pair,
                d["map"],
                d["round"],
                z["t"][r[i]],
                "trader helper foe",
                z["b"][r[i]],
                choice[i],
                b[i],
                "speed",
                round(now[r[i], source[i]], 1),
                round(after[r[i], source[i]], 1),
                "brake",
                round(prob[i], 3),
                "late",
                np.round([raw[tag][i, 0] for tag in ("short", "pose", "average", "ensemble")], 3),
                "actual",
                meta["helper_time"][i],
                meta["danger_time"][i],
                truth[i, :3],
            )
    example = np.flatnonzero((z["t"][r] == 96878) & (b == 9))
    for i in example:
        print("former", choice[i], brake["pose"][r[i]], now[r[i]], after[r[i]], raw["short"][i], raw["pose"][i])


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
    extra = f.project(frame, z, bank, r, b)
    original, _ = f.make_tables(data["present"], snap, projection, extra)
    tables = {key: original[key][use] for key in ("move", "short", "mixed", "old")}
    tables["refit"] = np.c_[tables["short"], f.compact(extra["hold"][use]), f.compact(extra["stop"][use])]
    r, b = r[use], b[use]
    _, ix, demo = np.unique(sub.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    idx = r[ix]
    table, valid, target, choice, rotated, now, after = players(z, bank, events, r, b)
    groups.update(moving_helper=valid[r, choice], moving_rival=valid[r, b])
    for split, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        plan = cv[0][:, idx], cv[1][:, idx]
        assert np.array_equal(plan[1][:, demo], cv[1][:, r])
        clocks, rr, slot = brakes(frame, z, r, b, plan, idx, demo, table, valid, target, choice, rotated)
        raw = forecasts(
            tables, {k: t[use] for k, t in extra.items()}, snap[use], y, demo, plan, clocks, r, b, choice, rotated
        )
        score_brakes(out, frame, split, target, clocks, rr, slot, "moving")
        keep = np.unique(np.c_[z["event"][rr], slot], axis=0, return_index=True)[1]
        score_brakes(out, frame, split, target, clocks, rr[keep], slot[keep], "first_moving")
        for who, name in ((choice, "selected"), (b, "opponent")):
            keep = np.flatnonzero(valid[r, who])
            score_brakes(out, frame, split, target, clocks, r[keep], who[keep], name)
        compare(out, sub, split, groups, y, raw)
        print(
            split,
            len(rr),
            round(time.monotonic() - start, 1),
            {k: round(float(((val[:, 0] - y[:, 0]) ** 2).mean()), 7) for k, val in raw.items()},
        )
        if split == "strict":
            audit(
                out,
                sub,
                z,
                r,
                b,
                choice,
                y,
                raw,
                clocks,
                target,
                valid,
                now,
                after,
                {k: t[use] for k, t in meta.items()},
            )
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
