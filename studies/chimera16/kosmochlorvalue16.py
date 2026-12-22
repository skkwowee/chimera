"""Kosmochlor. Do helpers brake and recover weapon accuracy before firing?

Jadeite narrow openings. Raw pose, gun penalty and recoil through the
reading feed forecasts. Later samples serve only for event labels. Test
specific weapons, motion and allied substitutes, re-fitting by teams and
maps in development. Two builds share an in-memory raw telemetry scan.
No validation or independent confirmation rounds.

A moving helper has a loaded firearm and two-tick horizontal speed
>=100 game units/s at the reading. A brake is the first later sample
at <=64 units/s. Event Brake requires this within 32 ticks. Brake_first
requires it strictly before the first gunshot, up to +64 ticks. A burst
start requires that first gunshot and a gap of at least 16 ticks from
the last discharge. Brake_burst requires both with weapon unchanged
and helper alive through firing. Quick requires firing within eight
ticks of braking. Firsthit is damage to the original shooter between
burst start and eight ticks later, capped at +64. It can include another
bullet. A brake need not persist. Fire_slow tests speed one tick before
discharge. Decay requires >=25% reduction in positive raw accuracy
penalty before the first discharge. Median penalty and recoil compare
now and one tick before firing within the same-weapon firing subset.
Delta_mean averages nonnegative penalty reductions. Gap and Stop_tick
use only qualifying Brake_burst rows. These are descriptive proxies,
not measurements of bullet dispersion, perception or intention.

Fine extends Omphacite Motion with recent sub-window deceleration.
Gun adds weapon identity and movement interactions. Own adds log
accuracy penalty, recoil, their recent history and discharge clocks.
Usage omits the new penalty and recoil terms. Peer substitutes a
living teammate's current weapon data, Old uses own state eight ticks
earlier. Generic adds only braking interactions to Gun. Specific adds
gun-specific brake, accuracy, recoil and rest interactions to Own.
Race combines Own with projected sight at hypothetical deceleration
rates and current fire or burst readiness. Branch scores integrate
training-only conditional forecasts at estimated branch probabilities.

Overlapping readings, small weapon strata and model selection limit
inference. Series resampling keeps fitted forecasts fixed. First selects
one qualifying reading per round and subgroup. Win is helper-side win.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import jadeitevalue16 as j
import numpy as np
import omphacitevalue16 as o
import pandas as pd
from estuarygun16 import COLS, DemoParser, sources

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-kosmochlorvalue.csv"
REPORT = c.OUT / "kosmochlorvalue.csv"
FIELDS = [*COLS, "X", "Y", "is_scoped", "duck_amount"]
STEPS = np.arange(-8, 65)
NOW = 8


def telemetry(s, z):
    keys = (s.series.astype(str) + "/" + s.demo).to_numpy()
    groups = pd.Series(keys).groupby(keys).indices
    lookup = {k: p for p, k in sources() if k in groups}
    assert len(lookup) == len(groups) <= 83
    n = len(s)
    stats = np.empty((n, 10, len(FIELDS)), "f")
    items = np.empty((n, 10), "U48")
    hist = np.empty((n, len(STEPS), len(FIELDS)), "f")
    guns = np.empty((n, len(STEPS)), "U48")
    begin = time.monotonic()
    for count, (name, ix) in enumerate(groups.items(), 1):
        t = z["tick"][ix, None] + STEPS
        start = z["start"][ix]
        parser = DemoParser(str(lookup[name]))
        tab = parser.parse_ticks(
            ["team_num", "active_weapon_name", *FIELDS], ticks=np.unique(np.r_[start, t.ravel()]).tolist()
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for a in np.unique(start):
            at = tab.loc[a]
            order = np.array([j for team in (2, 3) for j in sorted(at.index[(at.team_num == team) & (at.health > 0)])])
            assert len(order) == 10
            idx = ix[start == a]
            for ticks, ids, values, names in [
                (np.repeat(z["tick"][idx], 10), np.tile(order, len(idx)), stats, items),
                ((z["tick"][idx, None] + STEPS).ravel(), np.repeat(order[z["b"][idx]], len(STEPS)), hist, guns),
            ]:
                block = tab.reindex(pd.MultiIndex.from_arrays([ticks, ids]))
                names[idx] = block.active_weapon_name.fillna("").str.lower().to_numpy().reshape(len(idx), -1)
                values[idx] = block[FIELDS].to_numpy(dtype="f", na_value=np.nan).reshape(len(idx), -1, len(FIELDS))
        for i, k in ((10, 5), (8, 8)):
            np.testing.assert_array_equal(np.nan_to_num(stats[ix, :, i]), z["pos"][ix, :, k])
        if count % 10 == 1 or count == len(groups):
            print("parsed", count, len(groups), round(time.monotonic() - begin, 2), flush=True)
    np.testing.assert_array_equal(stats[np.arange(n), z["b"]], hist[:, NOW])
    print("guns", pd.Series(guns[:, NOW]).value_counts().to_dict(), flush=True)
    print("quantiles", np.nanquantile(hist[:, NOW, [1, 2, 5]], [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1], axis=0), flush=True)
    return stats, items, hist, guns


def build(z, x, cols, timing, stats, items, hist, guns, bank, paths):
    mat, idx, _ = o.design(z, x, cols, timing, bank, paths)
    baseline = mat[:, idx["control"]]
    keys = {"ready": np.searchsorted(idx["control"], idx["ready"]), "motion": np.arange(baseline.shape[1])}
    assert np.array_equal(baseline[:, keys["ready"]], mat[:, idx["ready"]])
    n = len(x)
    r = np.arange(n)
    b = z["b"]
    raw = np.nan_to_num(hist[:, : NOW + 1])
    speeds = []
    for lag in (1, 2, 4, 8):
        v = (raw[:, lag:, 13:15] - raw[:, :-lag, 13:15]) * (64 / lag)
        speeds.append(c.norm(v).clip(0, 300))
    speed = speeds[1][:, -1]
    prior = speeds[1][:, -3]
    brake = (prior - speed) / 100
    peak = speeds[1].max(1)
    step = speeds[0][:, -1]
    turn = (c.unit(raw[:, -1, 13:15] - raw[:, -3, 13:15]) * c.unit(raw[:, -3, 13:15] - raw[:, -5, 13:15])).sum(1)
    yaw = timing["align"]
    dt = timing["delay"]
    loaded = timing["chosen"]
    near = bank["current"][:, :5].max(1)
    fast = np.exp(-dt / 10)
    stopped = (speed <= 64) & (peak >= 100)
    slow = speed <= 64
    approach = speed >= 100
    pace = speed / 240
    fine = np.column_stack(
        [
            step / 240,
            pace,
            speeds[2][:, -1] / 240,
            prior / 240,
            peak / 240,
            brake,
            turn,
            slow,
            approach,
            stopped,
            pace * yaw,
            brake * yaw,
            stopped * yaw,
            slow * near,
            near * yaw * fast,
            step / 240 * yaw,
            slow * yaw * near,
            pace * near,
            turn * yaw,
            stopped * near,
            stopped * fast,
            brake * fast,
        ]
    )
    labels = [
        "ak-47",
        "m4a1-s",
        "m4a4",
        "galil ar",
        "awp",
        "ssg 08",
        "famas",
        "mp9",
        "mac-10",
        "glock-18",
        "p250",
        "usp-s",
        "desert eagle",
        "tec-9",
        "five-seven",
    ]
    name = np.array(labels)
    code = np.column_stack([items[r, b, None] == name, timing["role"][:, None] == np.arange(4, 8)])
    base_gun = np.column_stack(
        [
            code,
            code * pace[:, None],
            code * yaw[:, None],
            raw[:, -1, 15:17],
            np.minimum(raw[:, -1, 1], 10) / 10,
            raw[:, -1, 7],
        ]
    )
    extra = []
    arms = []

    def add(arr):
        start = baseline.shape[1] + sum(a.shape[1] for a in extra)
        extra.append(arr)
        return np.arange(start, start + arr.shape[1])

    keys["fine"] = np.r_[keys["motion"], add(fine)]
    keys["gun"] = np.r_[keys["fine"], add(base_gun)]
    for actor in ("own", "peer", "old"):
        if actor == "peer":
            a = np.nan_to_num(stats[r, z["peer"]])
            same = items[r, z["peer"]] == items[r, b]
            before = a
        else:
            a = raw[:, -1] if actor == "own" else raw[:, 0]
            same = guns[:, 0] == guns[:, NOW]
            before = np.where(same[:, None], raw[:, 0], a)
        penalty = np.log1p(a[:, 2].clip(0, 2) * 100)
        change = np.log1p(before[:, 2].clip(0, 2) * 100) - penalty
        recoil = np.log1p(a[:, 5].clip(0, 15)) / 2
        last = (64 * (a[:, 0] - a[:, 6])).clip(0, 128)
        rest = np.exp(-last / 8)
        fire = np.exp(-last / 20)
        active = last <= 15
        remaining = np.maximum(0, 16 - last) / 16
        block = np.column_stack(
            [
                same,
                penalty,
                change,
                recoil,
                rest,
                fire,
                active,
                remaining,
                penalty * yaw,
                change * yaw,
                recoil * yaw,
                rest * yaw,
                active * near,
                rest * fast,
                rest * pace,
                fire * near,
                recoil * near,
                change * near,
                penalty * near,
                penalty * fast,
                rest * loaded,
                remaining * brake,
                recoil * pace,
                penalty * pace,
                rest * stopped,
                rest * near * yaw,
                rest * slow,
            ]
        )
        ids = add(block)
        keys[actor] = np.r_[keys["gun"], ids]
        if actor == "own":
            arms = [penalty, change, recoil, rest]
            keys["usage"] = np.r_[keys["gun"], ids[[0, 4, 5, 6, 7, 11, 12, 13, 14, 15, 20, 21, 24, 25, 26]]]
    specific = add(np.column_stack([code * t[:, None] for t in [*arms, brake, slow, stopped]]))
    keys["specific"] = np.r_[keys["own"], specific]
    keys["generic"] = np.r_[keys["gun"], specific[-3 * code.shape[1] :]]
    projections = []
    for duration in [2, 4, 8]:
        settle = np.ceil(np.maximum(0, speed - 64) / np.maximum((prior - speed) / 2, duration * 2)).clip(0, 32)
        earliest = np.maximum(dt, settle)
        fresh = np.maximum(earliest, (16 - (raw[:, -1, 0] - raw[:, -1, 6]) * 64))
        for planned in (earliest, fresh):
            for path in ("steady", "stop", "coast"):
                span = np.where(planned[:, None] <= j.H, paths[path], 0)
                p = span.max(1)
                lead = (span * np.exp(-j.H / 16)).max(1)
                projections.extend([p, lead, lead * yaw])
    keys["race"] = np.r_[keys["own"], add(np.column_stack(projections))]
    return np.column_stack([baseline, *extra]).astype(float), keys


def bursts(z, history, guns, timing, y):
    h = np.nan_to_num(history)
    n = len(h)
    t = STEPS[NOW:]
    r = np.arange(n)
    idx = t + NOW
    speed = c.norm(h[:, idx, 13:15] - h[:, idx - 2, 13:15]) * 32
    alive = h[:, idx, 10] > 0
    same = np.logical_and.accumulate((guns[:, idx] == guns[:, NOW, None]) & alive, axis=1)
    valid = timing["chosen"]
    gun = guns[:, NOW]
    with np.load(c.OUT / "popfire-local.npz") as f:
        a, events = c.window(f["events"], z["r"], z["tick"] - 65, 129)
    _, when, who, to, firearm, kind, dmg = events.T
    lag = when - z["tick"][a]
    ours = (who == z["b"][a]) & (firearm == 1)
    fire = ours & (kind == 2)
    shots = np.zeros((n, 129), bool)
    shots[a[fire], 64 + lag[fire]] = True
    old = np.where(shots[:, :65], 64 - np.arange(65), 999).min(1)
    nextshot = np.where(shots[:, 65:], np.arange(1, 65), 999).min(1)
    np.testing.assert_array_equal(nextshot, z["shot"])
    burst = (old + nextshot >= 16) & (nextshot <= 64)
    repeat = (nextshot <= 64) & ~burst
    fired = y["shot"] & valid & same[r, nextshot.clip(max=64)]
    start = (speed[:, 0] >= 100) & valid
    slow = (speed <= 64) & same
    crossing = np.where(slow, t, 999).min(1)
    before = (crossing < nextshot) & start
    halted = fired & before
    accurate = halted & burst
    after = nextshot - crossing
    quick = accurate & (after <= 8)
    first = np.where(nextshot <= 64, nextshot, 64) + NOW - 1
    eased = np.maximum(0, h[r, NOW, 2] - h[r, first, 2])
    current = h[r, NOW, 2]
    recoil = h[r, NOW, 5]
    decay = (current > 0) & (eased >= current * 0.25) & fired
    speed_first = speed[r, (nextshot - 1).clip(0, 64)]
    low = fired & (speed_first <= 64)
    firsthit = burst & y["named"] & (z["fire"] <= nextshot + 8) & (z["fire"] >= nextshot)
    y.update(
        brake=start & (crossing <= 32),
        fire_slow=low,
        brake_first=halted,
        burst=burst,
        burst16=burst & (nextshot <= 16),
        burst32=burst & (nextshot <= 32),
        continuation=repeat,
        brake_burst=accurate,
        quick=quick,
        decay=decay,
        firsthit=firsthit,
    )
    f = (old > 16) & valid
    d = timing["delay"]
    groups = dict(
        all=np.ones(n, bool),
        loaded=valid,
        moving=start,
        delayed=valid & (d > 1),
        delayed_moving=valid & (d > 1) & start,
        slow=valid & (speed[:, 0] <= 64),
        fresh=f,
        fresh_moving=f & start,
        penalty=valid & (current > 0),
        recoil=valid & (recoil > 0),
        recent=valid & (old <= 16),
        shot=fired,
        shot_moving=fired & start,
        halted=halted,
        brake_burst=accurate,
        quick=quick,
        late=accurate & ~quick,
        shot_running=fired & start & ~before,
        still_firing=halted & ~low,
        low_firing=halted & low,
        firstshot=fired & burst,
    )
    for key, mask in dict(
        ak=gun == "ak-47",
        m4=np.isin(gun, ["m4a1-s", "m4a4"]),
        sniper=timing["role"] == 4,
        pistol=timing["role"] == 6,
        smg=timing["role"] == 7,
        rifle=timing["role"] == 5,
    ).items():
        groups[key] = mask & valid
        groups[key + "_move"] = mask & start
        groups[key + "_fire"] = mask & fired & start
        groups[key + "_brake"] = mask & accurate
        groups[key + "_run"] = mask & fired & start & ~before
    info = dict(
        prior=old,
        stop=crossing,
        after=after,
        shot=nextshot,
        initial=speed[:, 0],
        speed=speed_first,
        penalty=current,
        pre=h[r, first, 2],
        delta=eased,
        recoil=recoil,
        last=h[r, first, 5],
    )
    return groups, info


def profile(rows, frame, z, truth, groups, info):
    tasks = (
        "brake",
        "brake_first",
        "brake_burst",
        "quick",
        "fire_slow",
        "decay",
        "burst",
        "continuation",
        "shot",
        "named",
        "firsthit",
        "win",
    )
    mat = np.column_stack([truth[k] for k in tasks])
    for name, mask in groups.items():
        if mask.sum() < 10:
            continue
        sub = mat[mask]
        ci = c.intervals(frame.iloc[mask], np.ones(mask.sum()), sub)
        a = groups["brake_burst"] & mask
        f = groups["shot"] & mask

        def med(key, sel):
            return np.median(info[key][sel]) if sel.any() else None

        for i, k in enumerate(tasks):
            rows.append(
                dict(
                    split="observed",
                    scope=name,
                    task=k,
                    model="rate",
                    n=len(sub),
                    rounds=len(np.unique(z["r"][mask])),
                    positive=sub[:, i].sum(),
                    observed=sub[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                    stop_tick=med("stop", a),
                    gap=med("after", a),
                    pre_speed=med("speed", f),
                    penalty_now=med("penalty", f),
                    penalty_pre=med("pre", f),
                    delta_mean=info["delta"][f].mean() if f.any() else None,
                    recoil_now=med("recoil", f),
                    recoil_pre=med("last", f),
                )
            )


def predict(cv, x, keys, y):
    tasks = list(y)
    n = np.arange(len(x))
    out = ar.fit(x, keys, np.column_stack(list(y.values())), cv, n)
    p = {k: {t: arr[:, i] for t, arr in out.items()} for i, k in enumerate(tasks)}
    staged = ("motion", "gun", "own", "specific", "race")
    idx = np.unique(np.concatenate([keys[tag] for tag in staged]))
    cols = {k: np.searchsorted(idx, keys[k]) for k in staged}
    names = ["named", "hit32", "firsthit", "win"]
    mat = np.column_stack([y[k] for k in names])
    for topic in ("brake_burst", "burst", "shot"):
        yes = ar.fit(x[:, idx], cols, mat, (cv[0] & y[topic], cv[1]), n)
        no = ar.fit(x[:, idx], cols, mat, (cv[0] & ~y[topic], cv[1]), n)
        for tag in staged:
            prob = p[topic][tag]
            for i, name in enumerate(names):
                p[name][topic + "_" + tag] = prob * yes[tag][:, i] + (1 - prob) * no[tag][:, i]
    return p


def examples(frame, z, y, groups, info, raw, guns):
    p = raw["named"]
    for key in ("ak_brake", "m4_brake", "pistol_brake", "delayed_moving", "shot_running", "quick"):
        for good in (True, False):
            sel = groups[key] & (y["named"] == good) & groups["shot"]
            if not sel.any():
                continue
            gain = p["specific"] - p["gun"] if good else p["specific"]
            i = np.flatnonzero(sel)[gain[sel].argmax()]
            row = frame.iloc[i]
            print(
                "case",
                key,
                good,
                row.pair,
                row["map"],
                row["round"],
                z["tick"][i],
                "JVB",
                z["j"][i],
                z["v"][i],
                z["b"][i],
                guns[i, NOW],
                "hit",
                z["fire"][i],
                "info",
                *[round(float(q[i]), 4) for q in info.values()],
                "p",
                *[round(p[t][i], 3) for t in ("motion", "gun", "own", "specific", "race", "shot_specific")],
                "win",
                y["win"][i],
            )


def evaluate(world, frame, z, x, cols, y, stats, items, hist, guns, dest):
    start = time.monotonic()
    timing = j.readiness(z, stats, items)
    bank = j.traces(frame, z)
    paths, _ = o.lines(z, frame, bank["current"], timing, o.actual(z))
    groups, info = bursts(z, hist, guns, timing, y)
    xx, keys = build(z, x, cols, timing, stats, items, hist, guns, bank, paths)
    print("build", xx.shape, round(time.monotonic() - start, 2), {k: v.sum().item() for k, v in groups.items()})
    assert np.isfinite(xx).all()
    rows = []
    profile(rows, frame, z, y, groups, info)
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        raw = predict(cv, xx, keys, y)
        print(s, round(time.monotonic() - start, 1))
        for task in (
            "brake",
            "brake_first",
            "brake_burst",
            "fire_slow",
            "quick",
            "decay",
            "burst",
            "burst16",
            "burst32",
            "continuation",
            "shot",
            "shot16",
            "shot32",
            "firsthit",
            "named",
            "hit32",
            "win",
        ):
            pred = raw[task]
            primary = ["specific", "own", "race"]
            if task in ("named", "win", "firsthit", "hit32"):
                primary += ["brake_burst_specific", "burst_specific", "shot_specific"]
            c.assess(rows, z, frame, s, task, y[task], pred, primary)
            if s != "strict" or task not in ("named", "brake_burst", "shot32", "firsthit", "burst32"):
                continue
            for g in (
                "fresh_moving",
                "moving",
                "ak_move",
                "m4_move",
                "pistol_move",
                "rifle_move",
                "smg_move",
                "delayed",
                "penalty",
                "recent",
            ):
                mask = groups[g]
                if mask.sum() < 50:
                    continue
                sub = {
                    tag: val[mask]
                    for tag, val in pred.items()
                    if tag
                    in (
                        "ready",
                        "motion",
                        "fine",
                        "gun",
                        "own",
                        "peer",
                        "old",
                        "specific",
                        "generic",
                        "race",
                        "usage",
                        "shot_specific",
                    )
                }
                c.assess(
                    rows,
                    dict(r=z["r"][mask]),
                    frame.iloc[mask],
                    s,
                    task + "_" + g,
                    y[task][mask],
                    sub,
                    ["specific", "own"],
                )
        if s == "strict":
            examples(frame, z, y, groups, info, raw, guns)
    pd.DataFrame(rows).to_csv(dest, index=False, float_format="%.10f")
    print("time", round(time.monotonic() - start, 1))


def study(world, frame, z, x, cols, y, stats, items, hist, guns):
    evaluate(world, frame, z, x, cols, y, stats, items, hist, guns, FILE)
    fresh = j.sample()
    for key in ("r", "tick", "j", "b", "v", "pos"):
        np.testing.assert_array_equal(z[key], fresh[2][key])
    evaluate(*fresh, stats.copy(), items.copy(), hist.copy(), guns.copy(), REPORT)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *telemetry(pack[1], pack[2]))


if __name__ == "__main__":
    main()
