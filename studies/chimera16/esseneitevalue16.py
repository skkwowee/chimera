"""Esseneite. Does estimated crosshair alignment anticipate a helper burst?

Jadeite opportunities from 83 development demos. Kosmochlor defines a
fresh burst by a preceding gap >=16 ticks, and a brake by a move from
>=100 to <=64 units/s before firing. At the tick before a first burst
through +64 require unchanged gun, both participants alive, at least
one unobstructed ray, no estimated smoke or recent flash, and head or
chest aim error within atan(16/distance) plus half a degree. This is
Aligned. Drift requires >=80 game units/s target speed perpendicular
to the line over eight ticks. Fixed and stale compare alignment against
a target frozen at the query or eight ticks before discharge minus one.
Off and Out describe clear but unaligned and missing sight respectively.
These post-query descriptors and subsets never enter forecast inputs.

Named is gun damage by this helper to the original shooter within 64
ticks. Firsthit uses the interval from fresh burst to eight ticks later,
clipped at +64. Early needs the same tick. Living requires damage before
victim death. Survive and Both_up additionally require the victim or
both allies respectively alive through +64. Trade requires that shooter
gun-kill the victim, then this helper gun-kill the shooter within 96
ticks, all within 128 ticks of query. Trade_alive needs helper survival
through 128 too. Win is final side win. Round ends censor event windows.

Ready is Jadeite. Aim adds normalized angular error and Motion includes
relative movement. Lead projects helper pose with eight ticks' travel,
target with up to 32 and crosshair either fixed or turning up to six
ticks. Wrong cycles target velocity over living opponents when possible.
Past shifts velocity four ticks earlier. Fixed zeros target motion, Still
zeros helper motion, Reverse and Turnback reverse target motion or aim
rotation. Log models fit logistic calibration
on leave-one-reading-out ridge scores from the training fold. Freeze
training normalization and compute the diagonal hat correction before
calibration. Overlap across training readings can bias this mapping. Branch predictions
integrate ridge heads fit within training outcomes using the estimated
logistic probability of alignment or of braking before a fresh burst.

Alert rows take one first call per round above threshold. Silent, Braked,
Aligned and Drift count misses only, Live and Trades count all calls.
High rows describe repeated Ready calls at threshold across all readings.
First in score tables is first qualifying reading per round. First_live,
brake and movement subgroups can be retrospective. Fixed-forecast series
intervals omit selection and refit variability. Spectator approximations
do not identify perception, intent or causal effects. Two full scoring
runs share a single in-memory raw weapon and movement extraction.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import hedenbergitevalue16 as h
import jadeitevalue16 as j
import kosmochlorvalue16 as ko
import numpy as np
import pandas as pd
from estuarygun16 import COLS, DemoParser, sources
from scipy.special import expit

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-esseneitevalue.csv"
REPORT = c.OUT / "esseneitevalue.csv"
FIELDS = [*COLS, "X", "Y", "is_scoped", "duck_amount", "Z", "yaw", "pitch", "flash_duration"]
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
    enemy = np.empty_like(hist)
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
                ((z["tick"][idx, None] + STEPS).ravel(), np.repeat(order[z["j"][idx]], len(STEPS)), enemy, None),
            ]:
                block = tab.reindex(pd.MultiIndex.from_arrays([ticks, ids]))
                if names is not None:
                    names[idx] = block.active_weapon_name.fillna("").str.lower().to_numpy().reshape(len(idx), -1)
                values[idx] = block[FIELDS].to_numpy(dtype="f", na_value=np.nan).reshape(len(idx), -1, len(FIELDS))
        for i, q in ((10, 5), (8, 8)):
            np.testing.assert_array_equal(np.nan_to_num(stats[ix, :, i]), z["pos"][ix, :, q])
        if count % 10 == 1 or count == len(groups):
            print("parsed", count, len(groups), round(time.monotonic() - begin, 2), flush=True)
    np.testing.assert_array_equal(stats[np.arange(n), z["b"]], hist[:, NOW])
    print("guns", pd.Series(guns[:, NOW]).value_counts().to_dict(), flush=True)
    print("quantiles", np.nanquantile(hist[:, NOW, [1, 2, 5]], [0, 0.5, 0.8, 0.9, 0.95, 0.99, 1], axis=0), flush=True)
    np.testing.assert_array_equal(stats[np.arange(n), z["j"]], enemy[:, NOW])
    return stats, items, hist, guns, enemy


def pose(data):
    out = np.zeros((*data.shape[:-1], 15), dtype="f")
    out[..., [0, 1, 2, 3, 4, 5, 11, 14]] = np.nan_to_num(data[..., [13, 14, 17, 18, 19, 10, 16, 20]])
    return out


def sight(src, target):
    error = j.e.angles(src, target, h.face(src))
    distance = c.norm(h.eye(src) - h.eye(target))
    width = np.degrees(np.arctan2(16, distance)) + 0.5
    return error / width, error


def labels(frame, z, hist, enemy, y, groups, info):
    r = np.arange(len(frame))
    t = (z["shot"] - 1).clip(0, 63)
    src = pose(hist[r, NOW + t])
    aim = pose(enemy[r, NOW + t])
    prior = pose(enemy[r, t])
    fixed = pose(enemy[:, NOW])
    valid = groups["firstshot"] & (src[:, 5] > 0) & (aim[:, 5] > 0)
    delay = frame.copy()
    delay["seconds"] += t / 64
    cloud = h.clouds(delay)
    rays = np.zeros(len(r))
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = h.rtcore_scene.EmbreeScene()
        mesh = h.TriangleMesh(scene, tri)
        center = aim[ix, :3].copy()
        center[:, 2] += 45 - 14 * aim[ix, 11]
        blocked = h.obscured(cloud, ix, h.eye(src[ix]), center)
        rays[ix] = h.cast(scene, src[ix], aim[ix]).mean(1) * ~blocked
        del mesh, scene, tri
    flash = np.nan_to_num(hist[:, :, 20])
    elapsed = t[:, None] - STEPS
    blind = ((elapsed > 0) & (src[:, 14, None] != flash) & (src[:, 14, None] > elapsed / 64)).any(1)
    line = valid & (rays > 0) & ~blind
    norm, angle = sight(src, aim)
    frozen, _ = sight(src, fixed)
    stale, _ = sight(src, prior)
    axis = c.unit(h.eye(aim) - h.eye(src))
    shift = aim[:, :3] - prior[:, :3]
    side = c.norm(np.cross(shift, axis)) * 8
    live = groups["firstshot"] & valid
    aligned = line & (norm <= 1)
    drift = (side >= 80) & valid
    held = groups["brake_burst"]
    info.update(angle=angle, error=norm, frozen=frozen, side=side, ray=rays)
    with np.load(c.OUT / "popfire-local.npz") as f:
        a, events = c.window(f["events"], z["r"], z["tick"], 128)
    _, tick, who, to, gun, kind, dmg = events.T
    dt = tick - z["tick"][a]
    death = kind == 1

    def first(mask):
        out = np.full(len(frame), 999)
        np.minimum.at(out, a[mask], dt[mask])
        return out

    died = first(death & (to == z["v"][a]))
    lost = first(death & (to == z["b"][a]))
    victim = first(death & (to == z["v"][a]) & (who == z["j"][a]) & (gun == 1))
    avenge = first(death & (to == z["j"][a]) & (who == z["b"][a]) & (gun == 1))
    named = y["named"]
    trade = (victim < avenge) & (avenge <= 128) & (avenge - victim <= 96)
    y.update(
        visible=line,
        aligned=aligned,
        stale=line & (stale <= 1),
        fixed=line & (frozen <= 1),
        aligned_brake=held & aligned,
        drift=drift,
        aligned_drift=aligned & drift,
        living=named & (z["fire"] < died),
        survive=named & (died > 64),
        both_up=named & (died > 64) & (lost > 64),
        after=named & (z["fire"] > died),
        trade=trade,
        trade_alive=trade & (lost > 128),
        early=named & (z["fire"] == z["shot"]) & y["burst"],
    )
    groups.update(
        first_live=live,
        visible=line,
        aligned=aligned,
        drift=drift,
        still=valid & ~drift,
        braked_clear=held & line,
        braked_aligned=held & aligned,
        braked_off=held & line & ~aligned,
        braked_out=held & ~line,
        braked_dead=held & ~valid,
        braked_drift=held & drift,
        braked_still=held & valid & ~drift,
        stale_only=line & (stale <= 1) & ~aligned,
        actual_only=aligned & (stale > 1),
        fixed_only=line & (frozen <= 1) & ~aligned,
        tracked=aligned & (frozen > 1),
        tight=line & (norm <= 0.5),
        partial=line & (norm > 0.5) & (norm <= 1),
        near_miss=line & (norm > 1) & (norm <= 2),
        wide=line & (norm > 2),
        hit=named,
        firsthit=y["firsthit"],
        trade=trade,
    )
    info.update(died=died, lost=lost, avenge=avenge)


def forecast_x(z, x, cols, clock, hist, enemy, bank):
    mat, idx = j.features(x, cols, z, clock, bank)
    base = mat[:, idx["ready"]]
    n = len(base)
    r = np.arange(n)
    own = pose(hist[:, : NOW + 1])
    opp = pose(enemy[:, : NOW + 1])
    src = own[:, -1]
    target = opp[:, -1]
    speed = (src[:, :3] - own[:, -5, :3]) / 4
    motion = (target[:, :3] - opp[:, -5, :3]) / 4
    previous = (opp[:, -5, :3] - opp[:, 0, :3]) / 4
    alias = c.rotate(z["pos"][:, :, 5] > 0)[r, z["j"]]
    bogus = z["pos"][r, alias]
    wrong = (bogus[:, :3] - z["old"][r, alias, :3]) / 8
    axis = c.unit(h.eye(target) - h.eye(src))
    now, error = sight(src, target)
    stale, _ = sight(own[:, 0], opp[:, 0])
    swing = h.angle(h.face(src), h.face(own[:, 0]))
    near = np.exp(-now.clip(0, 10) / 2)
    visible = bank["current"][:, 0]
    waiting = clock["delay"]
    ready = np.exp(-waiting / 12) * clock["chosen"]
    settled = c.norm(speed[:, :2]) * 64 <= 64
    late = bank["current"][:, 1:5].mean(1)
    prior = np.exp(-stale.clip(0, 10) / 2)
    distance = c.norm(h.eye(target) - h.eye(src))
    prox = np.exp(-distance / 900)
    align = np.exp(-error / 4)
    fresh = np.clip(near - prior, -1, 1)
    basic = np.column_stack(
        [
            near,
            near**2,
            stale <= 1,
            now <= 1,
            align,
            fresh,
            prior,
            swing.clip(0, 8) / 8,
            settled,
            settled * near,
            near * late,
            near * visible,
            near * ready,
            near * visible * ready,
            align * ready,
            align * late,
            prior * late,
            near * prox,
            near * clock["recent"],
            near * clock["chosen"],
            near * ready * late,
        ]
    )
    heading = np.cross(motion, axis)
    prior_heading = np.cross(previous, axis)
    drift = c.norm(heading) / 4
    closing = np.sum(motion * axis, axis=1) / 4
    pace = c.norm(speed) / 4
    decel = c.norm((own[:, -5, :3] - own[:, 0, :3]) / 4) / 4 - pace
    direction = np.sum(c.unit(heading) * c.unit(prior_heading), axis=1)
    strafe = c.norm(np.cross(speed, axis)) / 4
    delta = c.norm(np.cross(speed - motion, axis)) / 4
    catch = np.exp(-now.clip(0, 10) / 3)
    active = np.column_stack(
        [
            drift,
            closing,
            pace,
            decel,
            strafe,
            delta,
            direction,
            c.norm(motion) / 4,
            drift * visible,
            drift * near,
            drift * late,
            delta * near,
            delta * late,
            drift * prox,
            direction * near,
            drift * ready,
            pace * ready,
            decel * near,
            pace * near,
            delta * ready,
        ]
    )
    packed = [base]

    def add(key, data):
        start = sum(a.shape[1] for a in packed)
        packed.append(data)
        return np.arange(start, start + data.shape[1])

    keys = dict(ready=np.arange(base.shape[1]))
    keys["aim"] = np.r_[keys["ready"], add("aim", basic)]
    keys["motion"] = np.r_[keys["aim"], add("motion", active)]

    def track(velocity, own_speed, spin):
        step = np.array([4, 8, 12, 16, 24, 32])[None, :]
        ahead = np.repeat(target[:, None], step.size, axis=1)
        ahead[:, :, :3] += velocity[:, None] * step[:, :, None]
        me = np.repeat(src[:, None], step.size, axis=1)
        me[:, :, :3] += own_speed[:, None] * np.minimum(step, 8)[:, :, None]
        result = []
        history = (src[:, 3:5] - own[:, -5, 3:5] + 180) % 360 - 180
        for facing in (False, True):
            if facing:
                me[:, :, 3:5] += (history[:, None] * np.minimum(step, 6)[:, :, None] / 4).clip(-12, 12) * spin
            normalized, _ = sight(me, ahead)
            contact = np.exp(-normalized.clip(0, 16) / 2)
            open_ = bank["current"][:, step[0] // 4]
            armed = waiting[:, None] <= step
            available = contact * armed * open_
            result.extend(
                [
                    contact[:, 0],
                    contact[:, -1],
                    contact.max(1),
                    contact.mean(1),
                    available.max(1),
                    available.mean(1),
                    available[:, :3].max(1),
                    available.max(1) * catch,
                    available.max(1) * prox,
                    contact[:, 2] - near,
                    contact[:, 0] * ready,
                    contact[:, 0] * late,
                ]
            )
        return np.column_stack(result)

    for key, trajectory in dict(
        lead=(motion, speed, 1),
        past=(previous, speed, 1),
        wrong=(wrong, speed, 1),
        fixed=(0 * motion, speed, 1),
        still=(motion, 0 * speed, 1),
        reverse=(-motion, speed, 1),
        turnback=(motion, speed, -1),
    ).items():
        keys[key] = np.r_[keys["motion"], add(key, track(*trajectory))]
    return np.column_stack(packed).astype(float), keys


def predict_logits(x, labels, cv):
    result = np.zeros_like(labels, float)
    for train, test in zip(*cv, strict=True):
        a = x[train]
        mean = a.mean(0)
        sd = a.std(0).clip(0.12)
        b = (x[test] - mean) / sd
        a = (a - mean) / sd
        y = labels[train].astype(float)
        mu = y.mean(0)
        gram = a.T @ a + 250 * np.eye(a.shape[1])
        inv = np.linalg.inv(gram)
        w = inv @ (a.T @ (y - mu))
        leverage = (1 / len(a) + ((a @ inv) * a).sum(1))[:, None]
        loo = (mu + a @ w - leverage * y) / (1 - leverage)
        s = loo - mu
        slope = np.zeros_like(mu)
        p = mu.clip(0.005, 0.995)
        intercept = np.log(p / (1 - p))
        for _ in range(10):
            est = expit(intercept + slope * s)
            var = est * (1 - est)
            u = var.sum(0) + 0.01
            v = (var * s).sum(0)
            t = (var * s * s).sum(0) + 1
            d = (y - est).sum(0) - 0.01 * intercept
            e = ((y - est) * s).sum(0) - slope
            den = u * t - v * v
            intercept += ((d * t - v * e) / den).clip(-1, 1)
            slope += ((u * e - v * d) / den).clip(-4, 4)
        result[test] = expit(intercept + slope * (b @ w))
    assert np.isfinite(result).all()
    return result


TASKS = (
    "aligned",
    "aligned_brake",
    "aligned_drift",
    "brake_burst",
    "firsthit",
    "early",
    "named",
    "living",
    "survive",
    "both_up",
    "after",
    "trade",
    "trade_alive",
    "win",
)


def predict(cv, x, keys, y):
    n = np.arange(len(x))
    labels = np.column_stack([y[k] for k in TASKS])
    out = ar.fit(x, keys, labels, cv, n)
    for tag in ("ready", "motion", "lead", "wrong"):
        out["log_" + tag] = predict_logits(x[:, keys[tag]], labels, cv)
    for event in ("aligned", "brake_burst"):
        hit = y[event]
        subset = {p: keys[p] for p in ("ready", "lead")}
        yes = ar.fit(x, subset, labels, (cv[0] & hit, cv[1]), n)
        no = ar.fit(x, subset, labels, (cv[0] & ~hit, cv[1]), n)
        for tag in subset:
            prob = out["log_" + tag][:, [TASKS.index(event)]]
            out[event + "_" + tag] = prob * yes[tag] + (1 - prob) * no[tag]
    return {task: {k: v[:, i] for k, v in out.items()} for i, task in enumerate(TASKS)}


def profile(rows, frame, z, y, groups):
    tasks = ("aligned", "early", "firsthit", "named", "survive", "both_up", "trade", "win")
    data = np.column_stack([y[t] for t in tasks])
    for name in (
        "all",
        "brake_burst",
        "quick",
        "late",
        "first_live",
        "visible",
        "braked_clear",
        "braked_aligned",
        "braked_off",
        "braked_out",
        "braked_dead",
        "braked_drift",
        "braked_still",
        "aligned",
        "tight",
        "partial",
        "near_miss",
        "wide",
        "aligned_drift",
        "stale_only",
        "actual_only",
        "fixed_only",
        "tracked",
        "ak_brake",
        "m4_brake",
        "pistol_brake",
        "sniper_brake",
        "trade",
        "hit",
    ):
        m = groups.get(name, y.get(name))
        if m.sum() < 8:
            continue
        tab = data[m]
        ci = c.intervals(frame.iloc[m], np.ones(len(tab)), tab)
        for i, key in enumerate(tasks):
            rows.append(
                dict(
                    split="observed",
                    task=key,
                    model="rate",
                    scope=name,
                    n=len(tab),
                    rounds=len(np.unique(z["r"][m])),
                    positive=tab[:, i].sum(),
                    observed=tab[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                )
            )


def alerts(rows, frame, z, y, raw, groups):
    for tag in ("ready", "lead", "log_ready", "log_motion", "log_lead", "log_wrong", "aligned_lead"):
        for cut in (0.3, 0.4, 0.6):
            p = raw["named"][tag]
            chosen = np.flatnonzero(p >= cut)
            take = chosen[np.unique(z["r"][chosen], return_index=True)[1]]
            if len(take) < 10:
                continue
            yes = y["named"][take]
            negative = take[~yes]
            ci = c.intervals(frame.iloc[take], np.ones(len(take)), yes[:, None])
            rows.append(
                dict(
                    split="alert",
                    task="named",
                    scope="first",
                    model=tag,
                    n=len(take),
                    cut=cut,
                    positive=yes.sum(),
                    observed=yes.mean(),
                    forecast=p[take].mean(),
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                    lead=np.median(z["fire"][take[yes]]) / 64 if yes.any() else None,
                    miss=len(negative),
                    silent=(~y["shot"][negative]).sum(),
                    braked=groups["brake_burst"][negative].sum(),
                    aligned=y["aligned"][negative].sum(),
                    drift=y["drift"][negative].sum(),
                    live=y["survive"][take].sum(),
                    trades=y["trade"][take].sum(),
                )
            )
    for cut in (0.4, 0.6):
        p = raw["named"]["ready"]
        flag = p >= cut
        for name, mask in dict(
            all=flag,
            hit=flag & y["named"],
            miss=flag & ~y["named"],
            braked_hit=flag & groups["brake_burst"] & y["named"],
            braked_miss=flag & groups["brake_burst"] & ~y["named"],
        ).items():
            if mask.sum() < 10:
                continue
            selected = np.flatnonzero(mask)
            for k in (
                "shot",
                "burst",
                "brake_burst",
                "firsthit",
                "aligned",
                "aligned_drift",
                "drift",
                "visible",
                "trade",
                "win",
            ):
                values = y[k][selected]
                rows.append(
                    dict(
                        split="high",
                        task=k,
                        scope=name,
                        model="ready",
                        n=len(values),
                        cut=cut,
                        positive=values.sum(),
                        observed=values.mean(),
                        forecast=raw["named"]["log_lead"][selected].mean(),
                    )
                )


def report(rows, z, frame, s, y, raw, groups):
    for task in TASKS:
        scores = raw[task]
        selected = ("ready", "lead", "log_ready", "log_motion", "log_wrong", "log_lead")
        if task in ("named", "firsthit", "aligned", "survive", "trade", "win"):
            selected += ("aim", "motion", "wrong", "fixed", "past", "reverse", "still", "turnback")
        if task in ("named", "firsthit", "survive", "trade", "win"):
            selected += ("aligned_lead", "brake_burst_lead")
        p = {k: scores[k] for k in selected}
        main = ["log_lead"]
        if task in ("named", "aligned", "firsthit"):
            main += ["lead"]
        if task == "named":
            main += ["aligned_lead"]
        c.assess(rows, z, frame, s, task, y[task], p, main)
        if s == "strict" and task in ("named", "aligned", "firsthit"):
            for name in (
                "moving",
                "delayed",
                "brake_burst",
                "first_live",
                "braked_drift",
                "braked_still",
                "fresh_moving",
                "high",
            ):
                mask = groups[name] if name != "high" else raw["named"]["ready"] >= 0.4
                sub = {k: p[k][mask] for k in ("ready", "log_ready", "log_motion", "lead", "log_lead", "log_wrong")}
                c.assess(
                    rows, dict(r=z["r"][mask]), frame.iloc[mask], s, task + "_" + name, y[task][mask], sub, main[:1]
                )


def cases(frame, z, y, groups, info, guns, p):
    base = p["named"]["ready"]
    updated = p["named"]["log_lead"]
    for tag in ("braked_aligned", "braked_off", "braked_out", "braked_drift", "tracked", "trade"):
        for positive in (True, False):
            mask = groups[tag] & (y["named"] == positive)
            if not mask.any():
                continue
            score = updated - base if positive else base
            i = np.flatnonzero(mask)[score[mask].argmax()]
            f = frame.iloc[i]
            print(
                "case",
                tag,
                positive,
                f.pair,
                f["map"],
                f["round"],
                z["tick"][i],
                "JVB",
                z["j"][i],
                z["v"][i],
                z["b"][i],
                guns[i, NOW],
                "hit",
                z["fire"][i],
                "stop shot deg ratio side ray died lost kill",
                *[
                    round(float(info[t][i]), 3)
                    for t in ("stop", "shot", "angle", "error", "side", "ray", "died", "lost", "avenge")
                ],
                "p",
                round(base[i], 3),
                round(updated[i], 3),
                "win",
                y["win"][i],
            )


def evaluate(world, frame, z, x, cols, y, stats, items, hist, guns, enemy, dest):
    start = time.monotonic()
    clock = j.readiness(z, stats, items)
    groups, info = ko.bursts(z, hist, guns, clock, y)
    labels(frame, z, hist, enemy, y, groups, info)
    bank = j.traces(frame, z)
    xx, keys = forecast_x(z, x, cols, clock, hist[:, : NOW + 1], enemy[:, : NOW + 1], bank)
    assert np.isfinite(xx).all()
    print("build", xx.shape, round(time.monotonic() - start, 1), {t: y[t].sum().item() for t in TASKS})
    rows = []
    profile(rows, frame, z, y, groups)
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        raw = predict(cv, xx, keys, y)
        print(s, round(time.monotonic() - start, 1))
        report(rows, z, frame, s, y, raw, groups)
        if s == "strict":
            alerts(rows, frame, z, y, raw, groups)
            cases(frame, z, y, groups, info, guns, raw)
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print("time", round(time.monotonic() - start, 1), len(out))


def study(world, frame, z, x, cols, y, stats, items, hist, guns, enemy):
    evaluate(world, frame, z, x, cols, y, stats, items, hist, guns, enemy, FILE)
    fresh = j.sample()
    for key in ("r", "tick", "j", "b", "v", "pos"):
        np.testing.assert_array_equal(z[key], fresh[2][key])
    evaluate(*fresh, stats.copy(), items.copy(), hist.copy(), guns.copy(), enemy.copy(), REPORT)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *telemetry(pack[1], pack[2]))


if __name__ == "__main__":
    main()
