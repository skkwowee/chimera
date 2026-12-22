"""Augite. Forecast timely covering fire at the instant of injury.

Development only. Score every eligible injury at impact, without requiring
later survival. Timely means a first teammate gun hit on the attacker 32 to
128 ticks later, long means 64 to 128. Earlier hits are negatives. Gate fits
a training-only unresolved episode model and a conditional hit model. Test
predictions multiply both probabilities on all held episodes.

Project recent velocity to 1 s using sampled clear eye paths, four body
rays and frozen smoke and flash proxies. This approximates potential lines,
not navigation, player perception or a causal effect. Alerts retain the first
threshold crossing per round within scope. Series resampling conditions on
the fitted forecasts and excludes model selection and fitting uncertainty.
"""

import time
from pathlib import Path

import aegirinevalue16 as ae
import aragonitebank16 as clock
import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import numpy as np
import pandas as pd
from competition16 import degrees
from deltagrid16 import read
from estuarygun16 import ROOT
from focalcover16 import cast
from reefhelp16 import flash
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = c.OUT / "augitevalue.csv"


def sample():
    # Use the impact clock only. No survivor test after the hit.
    d = c.development()[0]
    delta = read()
    all_z = clock.read()

    def key(t):
        return (t["r"] * 10**7 + t["tick"]) * 10 + t["j"]

    age = np.flatnonzero(all_z["age"] == 0)
    _, ia, idx = np.intersect1d(key(all_z)[age], key(delta), return_indices=True)
    z = {k: w[age[ia]] for k, w in all_z.items()}
    valid = z["live"][np.arange(len(idx)), z["j"]]
    z = {k: w[valid] for k, w in z.items()}
    idx = idx[valid]
    for k in ("r", "tick", "i", "j", "live"):
        np.testing.assert_array_equal(z[k], delta[k][idx])
    np.testing.assert_array_equal(z["x"], delta["x"][idx][:, [5, 2, 1, 0]])
    with np.load(c.OUT / "estuarygun-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(delta[k], f[k])
        x = f["x"][idx][:, [4, 1, 0]]
        now = f["items"][idx]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[delta["r"]]
    allitems = np.empty((len(names), 3, 10), "U48")
    for name, ix in pd.Series(names).groupby(names).indices.items():
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(ix, f["ids"])
            np.testing.assert_array_equal(delta["tick"][ix], f["tick"])
            slots = np.nan_to_num(f["x"][:, :, :, -1][:, [4, 1, 0]]).astype(int)
            allitems[ix] = f["items"][slots]
    items = allitems[idx]
    np.testing.assert_array_equal(items[:, 0], now)
    for a, b in ((10, 5), (8, 8)):
        np.testing.assert_array_equal(np.nan_to_num(x[:, :, :, a]), z["x"][:, :3, :, b])
    frame = d.iloc[z["r"]].reset_index(drop=True)
    r = np.arange(len(idx))
    j = z["i"]
    v = z["j"]
    assert (z["live"][r, v] & z["live"][r, j]).all()
    extra = np.column_stack([delta["dmg"][idx] / 100, z["x"][r, 0, v, 5] / 100, z["x"][r, 0, j, 5] / 100])
    roles = (r, v, j, np.zeros_like(r), extra, np.ones(len(r), bool))
    panel, info, series = ar.state(z, x, items)
    parts, masks, args = ae.aim(z, x, info, series, roles)
    assert args["friends"].any(1).all()
    targets, outcome = ae.labels(z, roles, args)
    print("pop", len(idx), len(np.unique(z["r"])), frame.series.nunique())
    f = dict(
        remaining=delta["remaining"][idx],
        dead=delta["died"][idx, j],
        lines=delta["line"][idx],
        last=delta["x"][idx, 4],
        raw=delta["x"][idx],
        damage=delta["damage"][idx],
        emit=delta["emit"][idx],
        helper=delta["helper"][idx],
    )
    return d, z, frame, roles, panel, info, series, items, parts, masks, args, targets, outcome, f


def geometry(z, roles, info, series, args, f):
    r, v, j, dt, _, _ = roles
    foreign = args["wrong"]
    ally = args["friends"]
    swap = args["alternative"]
    current = z["x"][:, 0]
    before = f["last"]
    movement = current[:, :, :3] - before[:, :, :3]
    old = (z["x"][:, 1, :, :3] - z["x"][:, 2, :, :3]) / 2
    aim = degrees(current)
    past = degrees(z["x"][:, 1])
    loaded = info["loaded"]
    wait = series["wait"]
    shot = z["activity"][:, :, 0]

    def one(k, mode):
        def take(h):
            return h[r, :, k]

        def peak(h):
            return np.where(ally, h, 0).max(1)

        def alternate(h):
            return h[r[:, None], swap]

        pos = current[:, :, :3]
        delta = pos[r, k, None] - pos
        distance = c.norm(delta)
        speed = c.norm(movement) / 27.5
        close = np.exp(-distance / 900)
        side = np.exp(-c.norm(pos[r, v, None] - pos) / 600)
        ready = loaded * np.exp(-wait / 48)
        yaw = take(aim)
        prev = take(past)
        source = aim[r, k]
        sight = take(z["seen"][:, 0]) & (current[:, :, 14] <= 0)
        earlier = take(z["seen"][:, 1]) & (z["x"][:, 1, :, 14] <= 0)
        fan = np.exp(-yaw / 30.0)
        align = np.exp(-yaw / 12.0)
        opened = sight * fan
        direction = movement
        if mode == "old":
            direction = old
        if mode == "reverse":
            direction = -movement
        if mode == "still":
            direction = np.zeros_like(movement)
        if mode == "swap":
            direction = alternate(movement)
        trace = f["lines"][r, :, :, k]
        rays = trace[:, 2:4] if mode == "reverse" else trace[:, :2]
        if mode == "still":
            rays = np.stack([sight, sight], 1)
        if mode == "swap":
            rays = np.stack([alternate(h) for h in rays.transpose(1, 0, 2)], 1)
        if mode == "lag":
            rays = np.stack([earlier, earlier], 1)
        if mode == "shape":
            rays = np.ones_like(rays)
        if mode == "timing":
            ready = loaded * np.exp(-series["old"] / 48)
        if mode == "wrong_clock":
            ready = alternate(ready)
        if mode == "orientation":
            fan = np.exp(-prev / 30)
        if mode == "wide":
            fan = fan * 0 + 1
        drift = direction[r, k, None] - direction
        if mode == "swap":
            drift = movement[r, k, None] - direction
        approach = (-(c.unit(delta) * drift).sum(2) / 27.5).clip(-2, 2)
        advance = ((c.unit(delta) * direction).sum(2) / 27.5).clip(-1, 1)
        toward = ((c.unit(pos[r, v, None] - pos) * direction).sum(2) / 27.5).clip(-1, 1)
        yaw_delta = ((prev - yaw) / 35.0).clip(-1, 1)
        if mode == "reverse":
            yaw_delta = -yaw_delta
        if mode == "still":
            yaw_delta *= 0
        if mode == "swap":
            yaw_delta = alternate(yaw_delta)
        if mode == "old":
            yaw_delta = ((take(degrees(z["x"][:, 2])) - prev) / 35).clip(-1, 1)
        opening = rays.max(1)
        effective = opening * fan * ready
        screened = effective * ~sight
        forecast = close * fan * ready
        latent = close * fan * ~sight
        surge = np.exp(-shot / 18)
        target = np.exp(-source / 30)
        velocity = np.array(
            [
                peak(t)
                for t in (
                    approach,
                    advance,
                    toward,
                    advance * fan,
                    approach * fan,
                    toward * fan,
                    forecast * advance,
                    latent * advance,
                    forecast * yaw_delta,
                    latent * yaw_delta,
                    opening,
                    opening * fan,
                    opening * close,
                    effective,
                    screened,
                    screened * advance,
                    screened * approach,
                    effective * target,
                    effective * surge,
                    opening * ready,
                    opening * side,
                    opening * (1 - target),
                    rays[:, 0] * fan * ready,
                    rays[:, 1] * fan * ready,
                )
            ]
        ).T
        anchor = np.array(
            [
                peak(t)
                for t in (
                    close * fan,
                    latent,
                    forecast,
                    fan * side,
                    forecast * ~sight,
                    opened * ready,
                    opened * close,
                    align * loaded,
                    fan * surge,
                    close * surge,
                    side * surge,
                    target * align,
                    target * sight,
                    fan * speed.clip(0, 1),
                    side * close,
                    ready * side,
                    close * ready * ~sight,
                    ready * surge,
                    fan * (shot < 16),
                    close * (shot < 16),
                    earlier * np.exp(-prev / 20),
                    earlier * ready,
                    fan * target * ~sight,
                )
            ]
        ).T
        return anchor, velocity, effective, opening

    anchor, advance, weight, opened = one(j, "now")
    bank = dict(advance=advance)
    for tag in ("old", "reverse", "still", "swap", "lag", "shape", "timing", "orientation", "wrong_clock", "wide"):
        bank[tag] = one(j, tag)[1]
    bank["other"] = one(foreign, "now")[1]
    output = dict(
        projected=(opened * ally).max(1) > 0,
        point=(weight * ally).max(1) > 0.05,
        best=np.where(ally, weight, -1).argmax(1),
        weight=weight,
    )
    return anchor, bank, output


def trajectories(z, frame, roles, args, info, series, f):
    _, v, j, _, _, _ = roles
    pos = z["x"][:, 0]
    blind = flash(dict(x=f["raw"]))
    smoke = clouds(frame.assign(seconds=z["sec"]))
    steps = np.array([0, 8, 16, 24, 32, 48, 64])
    names = ("trace", "reverse_path", "static", "ally", "enemy", "past", "donor", "wrong")
    line = {k: np.zeros((len(pos), 10, len(steps)), "f") for k in names}
    recent = (pos[:, :, :3] - f["last"][:, :, :3]) / 8.0
    lagged = (z["x"][:, 1, :, :3] - z["x"][:, 2, :, :3]) / 16.0

    def eye(x):
        c = x[:, :3].copy()
        c[:, 2] += 64 - 18 * x[:, 11]
        return c

    for name, ix in frame.groupby("map").indices.items():
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, triangles)
        a, h = np.nonzero(args["friends"][ix])
        b = ix[a]
        source = j[b]
        different = args["wrong"][b]
        peer = args["alternative"][b, h]

        def project(slot, velocity, b=b, scene=scene):
            state = pos[b, slot]
            start = eye(state)
            change = velocity[:, :, None] * steps
            wanted = start[:, :, None] + change
            origin = np.repeat(start, len(steps), axis=0)
            dest = wanted.transpose(0, 2, 1).reshape(-1, 3)
            mask = c.norm(origin - dest) > 0
            mask[mask] = clear(scene, origin[mask], dest[mask])
            ok = mask.reshape(len(state), len(steps))
            last = np.maximum.accumulate(ok * steps, axis=1)
            result = np.repeat(state[:, None, :], len(steps), axis=1)
            result[:, :, :3] += last[:, :, None] * velocity[:, None]
            return result

        helper = project(h, recent[b, h])
        target = project(source, recent[b, source])
        origins = helper[:, 0]
        goals = target[:, 0]

        def assess(tag, left, right, b=b, h=h, scene=scene):
            for tick in range(len(steps)):
                if tick == 0 and tag not in ("trace", "wrong"):
                    line[tag][b, h, tick] = line["trace"][b, h, tick]
                    continue
                x = left if left.ndim == 2 else left[:, tick]
                y = right if right.ndim == 2 else right[:, tick]
                goal = y[:, :3].copy()
                goal[:, 2] += 45 - 14 * y[:, 11]
                visible = cast(scene, x, y).mean(1)
                open_ = ~obscured(smoke, b, eye(x), goal) & ~blind[b, h]
                line[tag][b, h, tick] = visible * open_

        assess("trace", helper, target)
        for tag, x, y in [
            ("reverse_path", project(h, -recent[b, h]), project(source, -recent[b, source])),
            ("ally", helper, goals),
            ("enemy", origins, target),
            ("past", project(h, lagged[b, h]), project(source, lagged[b, source])),
            ("donor", project(h, recent[b, peer]), target),
            ("wrong", helper, project(different, recent[b, different])),
        ]:
            assess(tag, x, y)
        line["static"][b, h] = line["trace"][b, h, :1]
        del mesh, scene, triangles
    return line


def new_paths(z, roles, args, info, series, line):
    r, v, j, _, _, _ = roles
    ally = args["friends"]
    current = z["x"][:, 0]
    degrees_now = degrees(current)
    earlier = degrees(z["x"][:, 1])
    lag = series["wait"]
    activity = z["activity"][:, :, 0]

    def choose(tag):
        source = args["wrong"] if tag == "wrong" else j
        d = c.norm(current[:, :, :3] - current[r, source, None, :3])
        yaw = degrees_now[r, :, source] if tag != "prior_face" else earlier[r, :, source]
        aim = np.exp(-yaw / 28.0)
        held = info["loaded"]
        ready = held * np.exp(-lag / 48)
        near = np.exp(-d / 1250.0)
        if tag == "no_direction":
            aim = np.ones_like(aim)
        if tag == "no_clock":
            ready = held.astype(float)
        if tag == "wrong_time":
            ready = ready[r[:, None], args["alternative"]]
        if tag == "wrong_face":
            aim = aim[r[:, None], args["alternative"]]
        pace = aim * near * (0.3 + 0.7 * ready)
        support = line.get(tag, line["trace"])
        now = support[:, :, 0]
        soon = support[:, :, 1:3].max(2)
        late = support[:, :, 3:].max(2)
        eventual = np.maximum(soon, late)
        fresh = eventual * (now == 0)
        second = late * ((now == 0) & (soon == 0))
        both = late * soon
        score = second * pace
        waiting = lag > 16
        fired = np.exp(-activity / 12.0)

        def peak(x):
            return (ally * x).max(1)

        def count(x):
            return (ally * x).sum(1)

        feats = [
            peak(now),
            peak(now * pace),
            peak(now * aim),
            peak(now * near),
            peak(now * ready),
            peak(soon),
            peak(soon * pace),
            peak(late),
            peak(late * pace),
            peak(fresh),
            peak(fresh * pace),
            peak(fresh * near),
            peak(fresh * aim),
            peak(fresh * ready),
            peak(second),
            peak(score),
            peak(second * near),
            peak(second * aim),
            peak(second * ready),
            peak(eventual * aim),
            peak(eventual * ready),
            peak(eventual * near),
            peak(eventual * fired),
            peak(eventual * waiting),
            peak(both),
            peak(both * pace),
            count(fresh),
            count(second),
            count(eventual * aim),
        ]
        return np.column_stack(feats), score, second, fresh

    additions = {}
    for name in [*line, "prior_face", "wrong_face", "no_clock", "no_direction", "wrong_time"]:
        additions[name] = choose(name)[0]
    x, score, second, fresh = choose("trace")
    choice = np.where(ally, score, -1.0).argmax(1)
    return additions, dict(
        chosen=choice,
        second=(second * ally).max(1) > 0,
        new=(fresh * ally).max(1) > 0,
        ray=(line["trace"][:, :, 0] * ally).max(1) > 0,
        soon=(line["trace"][:, :, :3].max(2) * ally).max(1) > 0,
    )


def tasks(z, roles, targets, outcome):
    h = outcome["helper"]
    k = outcome["finish"]
    t = dict(
        early=h <= 16,
        timely=(h >= 32) & (h <= 128),
        long=(h >= 64) & (h <= 128),
        interval=(h >= 16) & (h <= 64),
        any=h <= 128,
        short=h <= 64,
        punish=(k >= 32) & (k <= 128),
        clean=(h >= 32) & (h <= 128) & (h < outcome["repeat"]),
        trade=targets["trade"],
        death=targets["death"],
        win=targets["win"],
    )
    for key, x in t.items():
        print("event", key, x.sum())
    return t


def design(panel, roles, parts, rich, bank):
    x, idx = ae.designs(panel, roles, parts)
    raw = x[:, idx["contact"]]
    context = x[:, idx["context"]]
    baseline = np.c_[raw, rich]
    values = [baseline]
    cols = dict(
        context=np.arange(context.shape[1]), contact=np.arange(raw.shape[1]), select=np.arange(baseline.shape[1])
    )
    offset = baseline.shape[1]
    for key, a in bank.items():
        values.append(a)
        cols[key] = np.r_[cols["select"], offset + np.arange(a.shape[1])]
        offset += a.shape[1]
    return np.column_stack(values), cols


def factor(cv, x, cols, target, ok):
    # The risk set only restricts training, never the held sample.
    keys = ("trace", "select", "static", "ally", "wrong", "donor")
    ids = np.unique(np.concatenate([cols[k] for k in keys]))
    small = {k: np.searchsorted(ids, cols[k]) for k in keys}
    r = np.arange(len(x))
    assert (target <= ok).all()
    p = ar.fit(x[:, ids], small, ok[:, None], cv, r)
    q = ar.fit(x[:, ids], small, target[:, None], (cv[0] & ok, cv[1]), r)
    return {"gate_" + k: p[k][:, 0] * q[k][:, 0] for k in keys}


def evaluate(rows, z, frame, s, x, cols, cv, bank, trials, outcome, mask, f):
    choices = {}
    for n, (tag, y) in enumerate(trials.items()):
        p = {k: w[:, n] for k, w in bank.items()}
        if tag in ("timely", "long"):
            cut = 32 if tag == "timely" else 64
            ok = (outcome["helper"] >= cut) & (f["remaining"] >= cut) & (f["dead"] >= cut)
            p.update(factor(cv, x, cols, y, ok))
            p["blend"] = 0.5 * (p["trace"] + p["gate_trace"])
            subset = {
                k: p[k]
                for k in (
                    "trace",
                    "gate_trace",
                    "gate_select",
                    "gate_static",
                    "gate_ally",
                    "gate_wrong",
                    "gate_donor",
                    "blend",
                )
            }
            c.assess(rows, z, frame, s, tag, y, subset, ["gate_trace"])
        c.assess(rows, z, frame, s, tag, y, p, ["trace"])
        choices[tag] = p
        if tag not in ("timely", "long", "short", "any"):
            continue
        for key in ("noray", "late_path", "path", "active", "short", "unfired", "hidden", "multiple", "hidden_delayed"):
            if s != "strict" and (key != "noray" or tag != "timely"):
                continue
            m = mask[key]
            keys = ["trace", "contact", "select", "reverse_path", "static", "ally", "enemy", "donor", "wrong"]
            if tag in ("timely", "long"):
                keys.append("gate_trace")
            c.assess(
                rows, dict(r=z["r"][m]), frame.iloc[m], s, tag + "_" + key, y[m], {k: p[k][m] for k in keys}, ["trace"]
            )
    return choices


def summaries(rows, z, frame, masks, trials, flags, outcome, args):
    a = np.arange(len(frame))
    choices = flags["chosen"]
    opponent = args["alternative"][a, choices]
    near = np.where(args["friends"], args["tight"], np.inf).argmin(1)
    named = outcome["h"][a, choices]
    delay = outcome["helper"]
    findings = dict(
        trials,
        named=(named == delay) & trials["timely"],
        swapped=(outcome["h"][a, opponent] == delay) & trials["timely"],
        nearest=(outcome["h"][a, near] == delay) & trials["timely"],
    )
    for k, m in masks.items():
        if k not in (
            "all",
            "active",
            "short",
            "noray",
            "path",
            "late_path",
            "unfired",
            "late_fresh",
            "late_active",
            "late_multiple",
            "silent",
            "hidden",
        ):
            continue
        if m.sum() < 5:
            continue
        x = np.column_stack(list(findings.values()))[m]
        ci = c.intervals(frame.iloc[m], np.ones(m.sum()), x)
        for i, t in enumerate(findings):
            rows.append(
                dict(
                    split="observed",
                    scope=k,
                    task=t,
                    model="incidence",
                    n=m.sum(),
                    positive=int(x[:, i].sum()),
                    rounds=len(np.unique(z["r"][m])),
                    score=x[:, i].mean(),
                    series_n=ci["series_n"][i],
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                )
            )


def calls(rows, z, frame, bank, masks, trials, future):
    t = future["helper"]
    for key in ("timely", "long", "any", "short"):
        y = trials[key]
        models = ["trace", "static", "contact", "ally", "donor"]
        if key in ("timely", "long"):
            models.append("gate_trace")
        for model in models:
            p = bank[key][model]
            for tag in ("all", "noray", "active", "late_path"):
                if tag not in ("all", "noray") and model not in ("trace", "gate_trace"):
                    continue
                for cut in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                    take = np.flatnonzero(masks[tag] & (p >= cut))
                    ix = take[np.unique(z["r"][take], return_index=True)[1]]
                    if len(ix) < 10:
                        continue
                    hit = y[ix]
                    h = t[ix]
                    pos = h[hit]
                    band = c.intervals(frame.iloc[ix], np.ones(len(ix)), hit[:, None])
                    rows.append(
                        dict(
                            split="strict",
                            scope=tag,
                            task="alert_" + key,
                            model=model,
                            cut=cut,
                            n=len(ix),
                            rounds=len(np.unique(z["r"][masks[tag]])),
                            positive=hit.sum(),
                            miss=(~hit).sum(),
                            outside_window=((~hit) & (h <= 128)).sum(),
                            silent=(h > 128).sum(),
                            observed=hit.mean(),
                            forecast=p[ix].mean(),
                            lead=np.median(pos) / 64 if len(pos) else None,
                            q25=np.quantile(pos, 0.25) / 64 if len(pos) else None,
                            series_low=band["series_low"][0],
                            series_high=band["series_high"][0],
                            series_n=band["series_n"][0],
                        )
                    )
            for b in range(6):
                m = np.digitize(p, [0.05, 0.1, 0.2, 0.3, 0.5]) == b
                if m.sum() < 10:
                    continue
                rows.append(
                    dict(
                        split="strict",
                        scope="all",
                        task="calib_" + key,
                        model=model,
                        cut=b,
                        n=m.sum(),
                        forecast=p[m].mean(),
                        observed=y[m].mean(),
                        positive=y[m].sum(),
                    )
                )


def replay(frame, z, roles, args, items, series, flags, masks, outcome, models, trials, lines):
    r, v, j, _, _, _ = roles
    for kind in ("timely", "long"):
        p = models[kind]["trace"]
        ref = models[kind]["static"]
        for key in ("late_path", "late_fresh", "late_active"):
            for hit in (True, False):
                take = masks[key] & (trials[kind] == hit)
                if hit:
                    take &= outcome["h"][r, flags["chosen"]] == outcome["helper"]
                if not take.any():
                    continue
                ids = np.flatnonzero(take)
                i = ids[(p[ids] - ref[ids]).argmax()]
                row = frame.iloc[i]
                a = flags["chosen"][i]
                print(
                    "case",
                    kind,
                    key,
                    hit,
                    row.pair,
                    row["map"],
                    row["round"],
                    z["tick"][i],
                    "source",
                    j[i],
                    "victim",
                    v[i],
                    "helper",
                    a,
                    "items",
                    items[i, 0, v[i]],
                    items[i, 0, a],
                    "wait",
                    series["wait"][i, v[i]],
                    series["wait"][i, a],
                    "line",
                    lines["trace"][i, a],
                    "p",
                    round(ref[i], 4),
                    round(p[i], 4),
                    round(models[kind]["gate_trace"][i], 4),
                    "first",
                    outcome["helper"][i],
                    "named",
                    outcome["h"][i, a],
                    "kill",
                    outcome["k"][i, a],
                    "victim died",
                    outcome["victim"][i],
                    "ally win",
                    trials["win"][i],
                )


def main(full=False):
    start = time.monotonic()
    d, z, frame, roles, panel, info, series, items, parts, masks, args, targets, outcome, f = sample()
    r, v, j, dt, _, _ = roles
    rich, bank, out = geometry(z, roles, info, series, args, f)
    lines = trajectories(z, frame, roles, args, info, series, f)
    additions, flags = new_paths(z, roles, args, info, series, lines)
    bank = {k: bank[k] for k in ("advance", "reverse", "still", "lag")}
    bank.update(additions)
    x, cols = design(panel, roles, parts, rich, bank)
    print("paths", round(time.monotonic() - start, 1))
    masks.update(noray=~flags["ray"], late_path=flags["second"] & ~flags["soon"], path=flags["new"] & ~flags["ray"])
    trials = tasks(z, roles, targets, outcome)
    y = np.column_stack(list(trials.values()))
    masks.update(
        hidden=~masks["LOS"],
        hidden_move=~masks["LOS"] & out["projected"],
        rising=~masks["LOS"] & out["point"],
        hidden_delayed=~masks["LOS"] & masks["active"],
    )
    masks["unfired"] = ~(args["friends"] & (z["activity"][:, :, 0] < 32)).any(1)
    masks["multiple"] = args["friends"].sum(1) > 1
    masks["silent"] = masks["noray"] & masks["unfired"]
    for tag, flag in [("fresh", "unfired"), ("active", "active"), ("multiple", "multiple")]:
        masks["late_" + tag] = masks["late_path"] & masks[flag]
    rows = []
    summaries(rows, z, frame, masks, trials, flags, outcome, args)
    print("inputs", x.shape, round(time.monotonic() - start, 1))
    for tag in (
        "all",
        "hidden",
        "hidden_move",
        "rising",
        "hidden_delayed",
        "active",
        "short",
        "covered",
        "noray",
        "late_path",
        "path",
    ):
        m = masks[tag]
        print("scope", tag, m.sum(), y[m].sum(0))
    for s, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        predictions = ar.fit(x, cols, y, cv, r)
        print(s, round(time.monotonic() - start, 1))
        if s == "strict":
            for k, p in predictions.items():
                print("score", k, np.mean((p - y) ** 2, 0).round(6).tolist())
        banks = evaluate(rows, z, frame, s, x, cols, cv, predictions, trials, outcome, masks, f)
        if s == "strict":
            calls(rows, z, frame, banks, masks, trials, outcome)
            replay(frame, z, roles, args, items, series, flags, masks, outcome, banks, trials, lines)
        if not full:
            break
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")
    print("time", round(time.monotonic() - start, 1))


if __name__ == "__main__":
    main(True)
