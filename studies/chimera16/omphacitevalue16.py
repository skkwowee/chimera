"""Omphacite. Stopping and re-peeking after a narrow projected opening.

Development only. Read exact weapon state at each Jadeite window.
Project helper and attacker on straight eight-tick velocity paths every
four ticks through one second. Freeze unseen future smoke, posture and
flash. Coast holds after 16 ticks of travel. Stop holds eight ticks
past the first projected line. Retreat reverses to eight ticks behind
that line. Return sends the helper back out after cover, delaying the
return to align with estimated readiness. Fast omits that delay. Donor
uses another living ally's timer. Settle stops the shooter after eight
ticks. These are stylized trajectories, not claims about actual intent.
Only predicted poses are allowed into model features.

The stop target needs a transition from at least 80 units per second to
at most 40 within four eight-tick samples. Reverse requires speed of at
least 80 and motion against the prior direction. Reopen is a later clear
sample after a clear and blocked sample with both players living.
Repeek additionally needs a velocity reversal. The sight label casts
actual sampled poses with the same frozen smoke and blindness assumptions.
Position error at +32 is only reported on helpers alive at that time.
All death and short episodes remain in forecast scoring.

Named means the helper damages the shooter within 64 ticks. Gate prices
damage conditional on stopping or reversing, using training-only branch
selection and held mixture probabilities. Win uses Enstatite's death,
damage and rotation probabilities. The first crossing per round is an
alert. Reading overlap and model selection limit inference. Intervals
resample development series with trained scores held fixed. Two full
opportunity builds and model runs share one in-memory weapon extraction.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import enstatitevalue16 as e
import hedenbergitevalue16 as h
import jadeitevalue16 as j
import numpy as np
import pandas as pd
from refugegrid16 import read
from sight16 import clear

H = j.H
FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-omphacitevalue.csv"
REPORT = c.OUT / "omphacitevalue.csv"


def actual(z):
    table = read()
    index = (table["r"] * 10**7 + table["tick"]) * 10 + table["j"]
    keys = (z["r"] * 10**7 + z["tick"] - z["age"]) * 10 + z["v"]
    order = np.argsort(index)
    row = order[np.searchsorted(index[order], keys)]
    np.testing.assert_array_equal(keys, index[row])
    np.testing.assert_array_equal(table["i"][row], z["j"])
    loc = np.searchsorted(table["off"], z["age"][:, None] + H, side="right") - 1
    times = table["off"][loc] - z["age"][:, None]
    assert (times <= H).all()
    mask = np.column_stack([np.ones(len(keys), bool), np.diff(times) > 0])
    ally = table["x"][row[:, None], loc, z["b"][:, None]]
    shooter = table["x"][row[:, None], loc, z["j"][:, None]]
    r = np.arange(len(keys))
    np.testing.assert_array_equal(ally[:, 0], z["pos"][r, z["b"]])
    np.testing.assert_array_equal(shooter[:, 0], z["pos"][r, z["j"]])
    return ally, shooter, mask


def schedule(initial, wait):
    # Represent forward distance in units of four ticks of current velocity.
    t = np.arange(len(H))
    time = np.broadcast_to(t, initial.shape)
    start = np.where(initial > 0, t, 16).min(1)[:, None]
    peak = np.minimum(16, start + 2)
    cover = np.maximum(0, start - 2)
    back = peak + (peak - cover)
    stop = np.minimum(time, peak)
    retreat = np.maximum(cover, np.minimum(peak, peak - (time - peak)))
    retreat = np.where(time <= peak, stop, retreat)

    def resume(delay):
        deploy = np.ceil(delay[:, None] / 4).astype(int)
        second = np.maximum(back + 1, deploy - (start - cover))
        return np.minimum(peak, retreat + np.maximum(time - second, 0))

    return dict(
        steady=time,
        settle=time,
        coast=np.minimum(time, 4),
        short=np.minimum(time, 2),
        stop=stop,
        retreat=retreat,
        returning=resume(wait["delay"]),
        fast=resume(np.zeros(len(initial))),
        donor=resume(wait["peer"]),
        dual=stop,
        dual_return=resume(wait["delay"]),
    )


def lines(z, frame, initial, wait, observed):
    a, b, valid = observed
    n = len(frame)
    r = np.arange(n)
    helper = z["pos"][r, z["b"]]
    shooter = z["pos"][r, z["j"]]
    velocity = (z["pos"][:, :, :3] - z["old"][:, :, :3]) / 8
    schedule_ = schedule(initial, wait)
    hashes = {key: np.zeros_like(initial) for key in [*schedule_, "actual", "both_fixed", "actor_return"]}
    miss = {key: np.zeros(n) for key in schedule_}
    smoke = h.clouds(frame)
    flash = ((helper[:, 14] != z["old"][r, z["b"], 14]) & (helper[:, 14] > 8 / 64)) | (
        (helper[:, 14] != z["lag"][r, z["b"], 14]) & (helper[:, 14] > 16 / 64)
    )
    for name, ix in frame.groupby("map").indices.items():
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = h.rtcore_scene.EmbreeScene()
        mesh = h.TriangleMesh(scene, triangles)

        def project(x, v, scene=scene):
            start = h.eye(x)
            origin = np.repeat(start, len(H) - 1, axis=0)
            dest = (start[:, None, :] + v[:, None, :] * H[None, 1:, None]).reshape(-1, 3)
            ok = clear(scene, origin, dest).reshape(len(x), -1)
            usable = np.c_[np.ones(len(x), bool), np.logical_and.accumulate(ok, axis=1)]
            reach = np.maximum.accumulate(usable * H, axis=1)
            result = np.repeat(x[:, None], len(H), axis=1)
            result[:, :, :3] += v[:, None, :] * reach[:, :, None]
            return result

        p = project(helper[ix], velocity[ix, z["b"][ix]])
        q = project(shooter[ix], velocity[ix, z["j"][ix]])
        prior = np.minimum(np.arange(len(H)), 2)
        same = np.repeat(p[:, :1], len(H), axis=1)
        still = np.repeat(q[:, :1], len(H), axis=1)
        shots = H // 4
        for key in hashes:
            if key == "actual":
                left, right = a[ix], b[ix]
            elif key == "both_fixed":
                left, right = same, still
            elif key == "actor_return":
                left, right = same, q[np.arange(len(ix))[:, None], schedule_["returning"][ix]]
            else:
                left = p[np.arange(len(ix))[:, None], schedule_[key][ix]]
                right = q[:, prior] if key in ("settle", "dual", "dual_return") else q[:, shots]
                miss[key][ix] = c.norm(left[:, 8, :2] - a[ix, 8, :2])
            x = left.reshape(-1, left.shape[2])
            y = right.reshape(-1, right.shape[2])
            body = y[:, :3].copy()
            body[:, 2] += 45 - 14 * y[:, 11]
            visible = h.cast(scene, x, y).mean(1)
            blocked = h.obscured(smoke, np.repeat(ix, len(H)), h.eye(x), body)
            hashes[key][ix] = (visible * ~blocked).reshape(len(ix), len(H)) * ~flash[ix, None]
        del mesh, scene, triangles
    np.testing.assert_array_equal(hashes["steady"], initial)
    return hashes, miss


def labels(z, y, observed, real):
    a, b, valid = observed
    live = (a[:, :, 5] > 0) & (b[:, :, 5] > 0)
    seen = (real > 0) & live
    r = np.arange(len(a))
    old = z["old"][r, z["b"]]
    delta = a[:, 0, :2] - old[:, :2]
    start = c.norm(delta) * 8
    step = np.diff(a[:, :9:2, :2], axis=1)
    speed = c.norm(step) * 8
    alive = a[:, 2:9:2, 5] > 0
    dot = (c.unit(delta)[:, None] * c.unit(step)).sum(2)
    stop = (start >= 80) & ((speed <= 40) & alive).any(1)
    reverse = (start >= 80) & ((speed >= 80) & (dot < -0.5) & alive).any(1)
    blocked = np.maximum.accumulate(seen & valid, 1) & ~seen & valid & live
    reopen = np.maximum.accumulate(blocked, 1) & seen & valid
    forward = np.diff(a[:, :, 0:2], axis=1)
    turned = (c.unit(delta)[:, None] * forward).sum(2) < -5
    prior = np.maximum.accumulate(np.c_[np.zeros(len(r), bool), turned], 1)
    repeat = (reopen & prior).any(1) & (start >= 80)
    y.update(
        stop=stop,
        reverse=reverse,
        change=stop | reverse,
        reopen=reopen.any(1),
        repeek=repeat,
        clear=seen[:, 8],
        span=seen[:, 2:9:2].sum(1) >= 2,
        late=(z["fire"] > 32) & (z["fire"] <= 64),
    )
    mask = dict(
        alive=alive[:, -1],
        moving=start >= 80,
        slow=start < 80,
        quick=start >= 160,
        change=stop | reverse,
        same=~(stop | reverse),
    )
    return mask


def design(z, x, cols, timing, bank, paths):
    first, idx = j.features(x, cols, z, timing, bank)
    base = first[:, idx["ready"]]
    r = np.arange(len(base))
    b = z["b"]
    p = z["pos"][r, b]
    q = z["pos"][r, z["j"]]
    old = z["old"][r, b]
    earlier = z["lag"][r, b]
    v = p[:, :3] - old[:, :3]
    prev = old[:, :3] - earlier[:, :3]
    pace = c.norm(v) / 30
    initial = c.norm(prev) / 30
    slowing = (initial - pace).clip(-1, 1)
    turn = (c.unit(v) * c.unit(prev)).sum(1)
    orientation = c.unit(q[:, :3] - p[:, :3])
    advance = (c.unit(v) * orientation).sum(1)
    lateral = c.norm(np.cross(v, orientation)) / 30
    opponent = c.norm(q[:, :3] - z["old"][r, z["j"], :3]) / 30
    yaw = timing["align"]
    prior = e.angles(old, z["old"][r, z["j"]], h.face(old))
    tracked = np.exp(-prior / 15)
    close = z["near"]
    wait = timing["delay"]
    armed = timing["chosen"] * np.exp(-wait / 24)
    ray = paths["steady"]
    prior_open = ray[:, 1:].max(1)
    stopped = (pace < 0.2) & (initial > 0.4)
    ready = wait <= 8
    reverse = (turn < -0.5) & (pace > 0.2) & (initial > 0.2)
    extra = np.column_stack(
        [
            initial,
            turn,
            slowing,
            stopped,
            reverse,
            advance,
            lateral,
            opponent,
            tracked,
            slowing * yaw,
            slowing * prior_open,
            lateral * yaw,
            opponent * prior_open,
            pace * armed,
            armed * prior_open,
            yaw * armed,
            tracked * prior_open,
            initial * prior_open,
            pace * prior_open,
            p[:, 11],
            p[:, 10],
        ]
    )
    design = np.column_stack([base, extra])
    keys = dict(ready=np.arange(base.shape[1]), control=np.arange(design.shape[1]))

    def project(view):
        mask = (H > 0) & (wait[:, None] <= H)
        good = np.where(mask, view, 0)
        mean = good[:, 1:].mean(1)
        latest = np.where(good > 0, H, 0).max(1) / 64
        start = np.where(good > 0, H, 80).min(1) / 80
        return np.column_stack(
            [
                view[:, 1:].mean(1),
                mean,
                latest,
                start,
                j.lengths(good > 0) / 64,
                good[:, 1:5].mean(1),
                good[:, 5:9].mean(1),
                good[:, 9:].mean(1),
                mean * yaw,
                mean * pace,
                mean * close,
                mean * slowing,
            ]
        )

    steady = paths["steady"]
    runs = (steady[:, 1:] > 0).any(1)
    late = runs & ~((steady > 0) & (wait[:, None] <= H) & (H > 0)).any(1)
    braking = (pace > 0.3) & (yaw > 0.3) & (ready | (slowing > 0.1))
    rule = np.where(
        (late & timing["chosen"])[:, None], paths["returning"], np.where(braking[:, None], paths["stop"], steady)
    )
    available = {k: v for k, v in paths.items() if k != "actual"}
    available["rule"] = rule
    piece = {}
    for tag, view in available.items():
        extension = project(view)
        take = np.arange(design.shape[1], design.shape[1] + extension.shape[1])
        keys[tag] = np.r_[keys["control"], take]
        piece[tag] = take
        design = np.column_stack([design, extension])
    for tag, names in [
        ("stop_only", ("coast", "stop", "settle")),
        ("pair", ("stop", "returning", "settle")),
        ("no_wait", ("stop", "fast", "settle")),
        ("swap", ("stop", "donor", "settle")),
        ("bundle", ("coast", "stop", "settle", "returning", "dual", "dual_return")),
        ("cross", ("steady", "short", "settle", "retreat", "both_fixed", "actor_return")),
    ]:
        keys[tag] = np.concatenate([keys["control"]] + [piece[k] for k in names])
    more = dict(
        expired=late & timing["chosen"],
        opening=runs,
        braking=braking,
        pausing=slowing > 0.2,
        aimed=yaw > 0.4,
        reopened=(paths["returning"][:, 9:] > 0).any(1) & late & timing["chosen"],
    )
    return design, keys, more


def law(cv, x, keys, y):
    n = np.arange(len(x))
    state = y["dead"].astype(int) + 2 * y["ally"]
    truth = dict(y, both=y["dead"] & y["ally"])
    truth.update({"cell" + str(i): (state == i) & y["swing"] for i in range(4)})
    direct = ar.fit(x, keys, np.column_stack(list(truth.values())), cv, n)
    raw = {name: {k: w[:, i] for k, w in direct.items()} for i, name in enumerate(truth)}
    codes = dict(ray="ready", control="control", wrong="cross", next="bundle")
    price = {key: {k: arr[name] for k, name in codes.items()} for key, arr in raw.items()}
    e.prices(cv, x, truth, price)
    for tag, data in price["win"].items():
        if tag not in codes:
            raw["win"]["price_" + tag] = data
    chosen = ("ready", "control", "pair", "bundle")
    idx = np.unique(np.concatenate([keys[tag] for tag in chosen]))
    cols = {k: np.searchsorted(idx, keys[k]) for k in chosen}
    changed = y["change"]
    names = ("named", "late", "span", "shot", "win")
    targets = np.column_stack([y[k] for k in names])
    yes = ar.fit(x[:, idx], cols, targets, (cv[0] & changed, cv[1]), n)
    no = ar.fit(x[:, idx], cols, targets, (cv[0] & ~changed, cv[1]), n)
    for tag in chosen:
        prob = raw["change"][tag]
        for i, key in enumerate(names):
            raw[key]["gate_" + tag] = prob * yes[tag][:, i] + (1 - prob) * no[tag][:, i]
    return raw


def profile(rows, frame, z, y, group, miss):
    tasks = ("stop", "reverse", "change", "reopen", "repeek", "named", "late", "shot", "span", "ally", "dead", "win")
    mat = np.column_stack([y[k] for k in tasks])
    for key, m in group.items():
        if m.sum() < 10:
            continue
        s = mat[m]
        ci = c.intervals(frame.iloc[m], np.ones(len(s)), s)
        for i, k in enumerate(tasks):
            rows.append(
                dict(
                    split="observed",
                    scope=key,
                    task=k,
                    model="rate",
                    n=len(s),
                    rounds=len(np.unique(z["r"][m])),
                    positive=s[:, i].sum(),
                    observed=s[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                )
            )
        if key not in ("all", "moving", "delayed", "slow_gun", "pausing", "aimed", "braking", "change", "expired"):
            continue
        take = m & group["alive"]
        errors = np.column_stack(list(miss.values()))[take]
        gains = errors[:, 0, None] - errors
        ci = c.intervals(frame.iloc[take], np.ones(len(errors)), gains)
        for i, tag in enumerate(miss):
            if not i:
                continue
            rows.append(
                dict(
                    split="observed",
                    scope=key,
                    task="position",
                    model=tag,
                    n=len(errors),
                    ref="steady",
                    score=errors[:, i].mean(),
                    base=errors[:, 0].mean(),
                    gain=gains[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                )
            )


def alerts(rows, frame, z, y, p, group):
    for model in ("ready", "control", "stop", "returning", "pair", "bundle", "gate_bundle"):
        q = p["named"][model]
        for name in ("all", "delayed", "moving", "hidden"):
            for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
                take = np.flatnonzero(group[name] & (q >= cut))
                selected = take[np.unique(z["r"][take], return_index=True)[1]]
                if len(selected) < 20:
                    continue
                positive = y["named"][selected]
                duration = z["fire"][selected[positive]] / 64
                ci = c.intervals(frame.iloc[selected], np.ones(len(selected)), positive[:, None])
                rows.append(
                    dict(
                        split="alert",
                        scope=name,
                        task="named",
                        model=model,
                        n=len(selected),
                        cut=cut,
                        rounds=len(np.unique(z["r"][group[name]])),
                        positive=positive.sum(),
                        miss=(~positive).sum(),
                        observed=positive.mean(),
                        forecast=q[selected].mean(),
                        lead=np.median(duration) if len(duration) else None,
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                    )
                )


def examples(frame, z, y, raw, paths, items, timing, group):
    p = raw["named"]["bundle"]
    for key in ("expired", "delayed", "moving", "change", "repeek", "stop", "reopen"):
        for good in (True, False):
            pick = group[key] & (y["named"] == good)
            if not pick.any():
                continue
            score = p - raw["named"]["ready"] if good else p
            i = np.flatnonzero(pick)[score[pick].argmax()]
            row = frame.iloc[i]
            print(
                "case",
                key,
                good,
                row.pair,
                row["map"],
                row["round"],
                z["tick"][i],
                "J V B",
                z["j"][i],
                z["v"][i],
                z["b"][i],
                "item",
                items[i, z["b"][i]],
                "wait",
                timing["delay"][i],
                "flags",
                y["stop"][i],
                y["reverse"][i],
                y["reopen"][i],
                y["repeek"][i],
                "shot",
                z["shot"][i],
                "hit",
                z["fire"][i],
                "p",
                *[round(raw["named"][k][i], 4) for k in ("ready", "control", "stop", "pair", "bundle", "gate_bundle")],
                "win",
                y["win"][i],
                "paths",
                *["".join(str(int(t * 4)) for t in paths[tag][i]) for tag in ("steady", "stop", "returning", "actual")],
            )


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    timing = j.readiness(z, stats, items)
    bank = j.traces(frame, z)
    observed = actual(z)
    paths, miss = lines(z, frame, bank["current"], timing, observed)
    group = labels(z, y, observed, paths["actual"])
    xx, keys, masks = design(z, x, cols, timing, bank, paths)
    group.update(masks)
    delay = timing["chosen"] & (timing["delay"] > 1)
    group.update(
        all=np.ones(len(x), bool),
        delayed=delay,
        slow_gun=delay & (timing["delay"] > 8),
        delayed_move=delay & group["moving"],
        hidden=~z["exposure"],
        open=z["exposure"],
        repeek=y["repeek"],
        stop=y["stop"],
        reopen=y["reopen"],
        stable_gun=timing["chosen"] & ~delay,
        locked=~timing["chosen"],
        turn=y["reverse"],
    )
    print("shape", xx.shape, {key: m.sum().item() for key, m in group.items()})
    rows = []
    profile(rows, frame, z, y, group, miss)
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        raw = law(cv, xx, keys, y)
        print(s, round(time.monotonic() - start, 1))
        for task in (
            "stop",
            "reverse",
            "change",
            "reopen",
            "repeek",
            "clear",
            "span",
            "shot",
            "named",
            "late",
            "ally",
            "dead",
            "win",
        ):
            pred = raw[task]
            primary = {
                "named": ["bundle", "pair", "gate_bundle", "stop"],
                "span": ["bundle", "stop"],
                "win": ["bundle", "price_motion_next"],
                "change": ["bundle", "control"],
            }.get(task, ["bundle"])
            c.assess(rows, z, frame, s, task, y[task], pred, primary)
            if s != "strict":
                continue
            print("score", task, {k: round(float(np.mean((p - y[task]) ** 2)), 6) for k, p in pred.items()})
            if task not in ("named", "span", "late", "reopen", "shot"):
                continue
            for key in (
                "moving",
                "delayed",
                "slow_gun",
                "delayed_move",
                "hidden",
                "expired",
                "pausing",
                "stable_gun",
                "opening",
            ):
                m = group[key]
                if m.sum() < 20:
                    continue
                names = (
                    "ready",
                    "control",
                    "steady",
                    "stop",
                    "settle",
                    "returning",
                    "pair",
                    "no_wait",
                    "swap",
                    "cross",
                    "bundle",
                    "gate_bundle",
                )
                compact = {k: p[m] for k, p in pred.items() if k in names}
                c.assess(rows, dict(r=z["r"][m]), frame.iloc[m], s, task + "_" + key, y[task][m], compact, ["bundle"])
        if s == "strict":
            alerts(rows, frame, z, y, raw, group)
            examples(frame, z, y, raw, paths, items, timing, group)
    pd.DataFrame(rows).to_csv(dest, index=False, float_format="%.10f")
    print("time", round(time.monotonic() - start, 1))


def study(world, frame, z, x, cols, y, stats, items):
    evaluate(world, frame, z, x, cols, y, stats, items, FILE)
    fresh = j.sample()
    for key in ("r", "tick", "b", "j", "v", "pos"):
        np.testing.assert_array_equal(z[key], fresh[2][key])
    evaluate(*fresh, stats.copy(), items.copy(), REPORT)
    assert filecmp.cmp(REPORT, FILE, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    stats, items = j.weapons(pack[1], pack[2])
    study(*pack, stats, items)


if __name__ == "__main__":
    main()
