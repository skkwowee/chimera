"""Jadeite. Does projected sight last until the supporting player can fire?

Enstatite development opportunities. Query the exact weapon and firing
timers at each reading. Cross-check ammunition, health and roster against
independently cached poses. Wait is the maximum positive primary or deploy
delay on a loaded, non-reloading firearm. It is a proxy for readiness.

Project both players along the past eight ticks of motion every four
ticks for one second. Stop at the last clear eye path and freeze current
smoke and flash estimates. Cast helper-to-shooter body rays. Duration is
the longest run of positive samples times four ticks. Ready masks rays
before the helper's estimated firing time. Loaded ignores weapon wait,
Swapped borrows a living ally's timer with own gun eligibility, Peer also
borrows eligibility. Reversed_time flips the projected sequence. The
opposite-direction line labels sample the next 8, 16, 24 and 32 ticks,
counting death and round end as closed. Lasting needs two open samples.

Named predicts this helper gun-damaging the shooter by +64, Shot is any
gun discharge, both after the reading. Gate multiplies the probability of
a discharge or hit by conditional damage, using the event flag only to
subset training. Win prices integrate Enstatite's death, damage and turn
cells over predicted probabilities. Price_motion uses Next and the suffix
_next uses Ready. Overlapping readings and exploratory selection limit
inference. First crossings count once per round and scope. Fixed-score
intervals resample series. Spectator estimates cannot establish intent.

One invocation parses raw development weapon telemetry once in memory.
Rebuild the opportunity inputs and rerun projections, training and scoring
independently for the reference and report. Check exact byte equality.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import enstatitevalue16 as e
import hedenbergitevalue16 as h
import numpy as np
import pandas as pd
from estuarygun16 import COLS, DemoParser, sources
from riebeckitevalue16 import classes
from sight16 import clear

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-jadeitevalue.csv"
REPORT = c.OUT / "jadeitevalue.csv"
DT = h.DT
H = np.arange(0, 65, 4)


def sample():
    world, z, frame, roles, vis, cue, data, series, args, o, candidates, y, labels, opened, held = e.gather()
    margin = e.margin(z, frame, vis, candidates, opened, args)
    x, cols, more = e.extract(z, roles, vis, cue, args, series, candidates, margin, opened, held)
    take = margin["nearby"]
    a, k, b = (col[take] for col in candidates)
    v, j = roles[1][a], roles[2][a]
    when = DT[k]
    n = len(a)
    now = z["tick"][a] + when
    start = z["tick"][a] - np.rint(z["sec"][a] * 64).astype(int)
    s = frame.iloc[a].reset_index(drop=True)
    s["seconds"] = z["sec"][a] + when / 64
    pos = vis["pos"][a, k]
    previous = vis["pos"][a, k - 1]
    age = vis["pos"][a, k - 2]
    live = pos[:, :, 5] > 0
    alt = c.rotate(live)[np.arange(n), b]
    source = z["r"][a]
    y = {name: t[take] for name, t in y.items()}
    y.update(named=o["h"][a, b] <= when + 64)
    line = vis["vis"][a[:, None], k[:, None] + np.arange(1, 5), b[:, None]] > 0
    y.update(clear16=line[:, 1], clear32=line[:, 3], lasting=line.sum(1) >= 2)
    with np.load(c.OUT / "popfire-local.npz") as f:
        idx, events = c.window(f["events"], source, now, 64)
    _, t, who, to, gun, kind, dmg = events.T
    firing = (who == b[idx]) & (kind == 2) & (gun == 1)
    shot = np.full(n, 999)
    np.minimum.at(shot, idx[firing], t[firing] - now[idx[firing]])
    hit = (who == b[idx]) & (to == j[idx]) & (kind == 0) & (gun == 1) & (dmg > 0)
    fire = np.full(n, 999)
    np.minimum.at(fire, idx[hit], t[hit] - now[idx[hit]])
    np.testing.assert_array_equal(fire <= 64, y["named"])
    y.update(shot16=shot <= 16, shot32=shot <= 32, shot=shot <= 64, hit16=fire <= 16, hit32=fire <= 32)
    pack = dict(
        r=source,
        tick=now,
        start=start,
        pos=pos,
        old=previous,
        lag=age,
        v=v,
        j=j,
        b=b,
        peer=alt,
        exposure=opened[take],
        age=when,
        fire=fire,
        shot=shot,
        seen=line,
        lag_wait=series["wait"][a, b],
        first_aim=more["yaw"][take],
        near=more["near"][take],
        yaw=more["err"][take],
        held=held[take],
        active=more["fast"][take],
        flash=margin["flash"][take],
    )
    print("sample", len(a), int(y["named"].sum()), int(y["shot"].sum()), flush=True)
    return world, s, pack, x[take], cols, y


def weapons(s, z):
    keys = (s.series.astype(str) + "/" + s.demo).to_numpy()
    groups = pd.Series(keys).groupby(keys).indices
    lookup = {k: p for p, k in sources() if k in groups}
    assert len(lookup) == len(groups) <= 83
    n = len(s)
    stats = np.empty((n, 10, len(COLS)), "f")
    items = np.empty((n, 10), "U48")
    begin = time.monotonic()
    for count, (name, ix) in enumerate(groups.items(), 1):
        t = z["tick"][ix]
        start = z["start"][ix]
        parser = DemoParser(str(lookup[name]))
        tab = parser.parse_ticks(["team_num", "active_weapon_name", *COLS], ticks=np.unique(np.r_[start, t]).tolist())
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for a in np.unique(start):
            at = tab.loc[a]
            order = [j for team in (2, 3) for j in sorted(at.index[(at.team_num == team) & (at.health > 0)])]
            assert len(order) == 10
            idx = ix[start == a]
            q = np.repeat(z["tick"][idx], 10)
            select = pd.MultiIndex.from_arrays([q, np.tile(order, len(idx))])
            block = tab.reindex(select)
            items[idx] = block.active_weapon_name.fillna("").str.lower().to_numpy().reshape(-1, 10)
            stats[idx] = block[COLS].to_numpy(dtype="f", na_value=np.nan).reshape(-1, 10, len(COLS))
        for i, j in ((10, 5), (8, 8)):
            np.testing.assert_array_equal(np.nan_to_num(stats[ix, :, i]), z["pos"][ix, :, j])
        if count % 5 == 1 or count == len(groups):
            print("parsed", count, len(groups), round(time.monotonic() - begin, 2), flush=True)
    return stats, items


def traces(frame, z):
    r = np.arange(len(frame))
    b, j = z["b"], z["j"]
    shot = z["pos"][r, j]
    ally = z["pos"][r, b]
    motion = (z["pos"][:, :, :3] - z["old"][:, :, :3]) / 8
    lag = (z["old"][:, :, :3] - z["lag"][:, :, :3]) / 8
    smoke = h.clouds(frame)
    flash = ((ally[:, 14] != z["old"][r, b, 14]) & (ally[:, 14] > 8 / 64)) | (
        (ally[:, 14] != z["lag"][r, b, 14]) & (ally[:, 14] > 16 / 64)
    )
    variants = ("current", "reverse", "past", "donor", "fixed", "enemy", "helper", "opposite")
    bank = {key: np.zeros((len(r), len(H)), "f") for key in variants}
    for name, ix in frame.groupby("map").indices.items():
        triangles = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = h.rtcore_scene.EmbreeScene()
        mesh = h.TriangleMesh(scene, triangles)

        def project(x, v, scene=scene):
            start = h.eye(x)
            origin = np.repeat(start, len(H) - 1, axis=0)
            dest = (start[:, None, :] + v[:, None, :] * H[None, 1:, None]).reshape(-1, 3)
            free = clear(scene, origin, dest).reshape(len(x), len(H) - 1)
            good = np.c_[np.ones(len(x), bool), np.logical_and.accumulate(free, 1)]
            reach = np.maximum.accumulate(good * H, 1)
            result = np.repeat(x[:, None], len(H), axis=1)
            result[:, :, :3] += v[:, None, :] * reach[:, :, None]
            return result

        left = ally[ix]
        right = shot[ix]
        mv = motion[ix, b[ix]]
        av = motion[ix, j[ix]]
        p = project(left, mv)
        q = project(right, av)
        still = np.repeat(right[:, None], len(H), axis=1)
        freeze = np.repeat(left[:, None], len(H), axis=1)
        for tag, l, t in [
            ("current", p, q),
            ("reverse", project(left, -mv), project(right, -av)),
            ("past", project(left, lag[ix, b[ix]]), project(right, lag[ix, j[ix]])),
            ("donor", project(left, motion[ix, z["peer"][ix]]), q),
            ("helper", p, still),
            ("enemy", freeze, q),
            ("opposite", q, p),
        ]:
            start = l.reshape(-1, l.shape[2])
            end = t.reshape(-1, t.shape[2])
            center = end[:, :3].copy()
            center[:, 2] += 45 - 14 * end[:, 11]
            exposed = h.cast(scene, start, end).mean(1)
            covered = h.obscured(smoke, np.repeat(ix, len(H)), h.eye(start), center)
            blind = flash[ix] if tag != "opposite" else z["flash"][ix]
            bank[tag][ix] = (exposed * ~covered).reshape(len(ix), len(H)) * ~blind[:, None]
        del mesh, scene, triangles
    np.testing.assert_array_equal(bank["opposite"][:, 0] > 0, z["exposure"])
    bank["fixed"][:] = bank["current"][:, :1]
    bank["reversed_time"] = bank["current"][:, ::-1]
    return bank


def lengths(mask):
    duration = np.zeros(len(mask), int)
    peak = np.zeros(len(mask), int)
    for col in mask.T:
        duration = (duration + 4) * col
        peak = np.maximum(duration, peak)
    return peak


def readiness(z, stats, items):
    normalized = items.copy()
    normalized[np.isin(items, ["p90", "pp-bizon", "m249", "negev", "sawed-off"])] = "mp9"
    group = classes(normalized)
    firearm = (group >= 4) & (group <= 7)
    rounds = np.nan_to_num(stats[:, :, 8])
    reloading = stats[:, :, 9] > 0
    loaded = firearm & (rounds > 0) & ~reloading
    primary = stats[:, :, 3] / 2 - stats[:, :, 0] * 64
    deployment = (stats[:, :, 4] - stats[:, :, 0]) * 64
    ticks = np.maximum(np.nan_to_num(primary), np.nan_to_num(deployment)).clip(0, 128)
    r = np.arange(len(loaded))
    b = z["b"]
    alias = z["peer"]
    chosen = loaded[r, b]
    delay = ticks[r, b]
    ammo = rounds[r, b]
    valid = chosen & np.isfinite(primary[r, b])
    role = group[r, b]
    recent = np.exp(-np.nan_to_num((stats[r, b, 0] - stats[r, b, 6]) * 64, nan=999).clip(0, 128) / 16)
    own = z["pos"][r, b]
    src = z["pos"][r, z["j"]]
    angle = e.angles(own, src, h.face(own))
    align = np.exp(-angle / 15)
    speed = c.norm(own[:, :3] - z["old"][r, b, :3]) / 30
    weapon = np.column_stack(
        [
            role[:, None] == np.arange(1, 9),
            chosen,
            valid,
            ammo.clip(0, 30) / 30,
            ammo <= 3,
            reloading[r, b],
            recent,
            np.nan_to_num(stats[r, b, 2]).clip(0, 1),
            np.nan_to_num(stats[r, b, 5]).clip(0, 8) / 8,
            align,
            align * chosen,
            speed * align,
        ]
    )
    clock = np.column_stack(
        [
            delay / 64,
            chosen * (delay <= 1),
            chosen * (delay <= 8),
            chosen * (delay <= 16),
            chosen * np.exp(-delay / 16),
            chosen * np.exp(-delay / 8) * align,
            ticks[r, z["j"]] / 64,
            loaded[r, z["j"]],
        ]
    )
    estimate = np.where(chosen, delay, 999)
    old = np.maximum(0, z["lag_wait"] - z["age"])
    print(
        "clocks",
        int(chosen.sum()),
        int(valid.sum()),
        int((estimate <= 1).sum()),
        int(((z["shot"] + 1 < estimate) & valid).sum()),
        flush=True,
    )
    return dict(
        weapon=weapon,
        clock=clock,
        chosen=chosen,
        valid=valid,
        delay=estimate,
        peer=np.where(loaded[r, alias], ticks[r, alias], 999),
        late=np.where(chosen, old, 999),
        same=np.where(chosen, ticks[r, alias], 999),
        role=role,
        align=align,
        angle=angle,
        recent=recent,
    )


def features(x, cols, z, timing, bank):
    base = x[:, cols["next"]]
    weapon = timing["weapon"]
    lag = timing["clock"]
    full = np.column_stack([base, weapon, lag])
    n = base.shape[1]
    keys = dict(next=np.arange(n), weapon=np.arange(n + weapon.shape[1]), clock=np.arange(full.shape[1]))
    direction = timing["align"]
    distance = z["near"]
    first = timing["recent"]

    def raw(ray):
        present = ray > 0
        span = lengths(present[:, 1:]) / 64
        avg = ray[:, 1:].mean(1)
        soon = np.where(present, H, 80).min(1) / 80
        return np.column_stack(
            [
                ray[:, 0],
                avg,
                span,
                soon,
                present[:, 1:].mean(1),
                ray[:, 1:5].mean(1),
                ray[:, 5:9].mean(1),
                ray[:, 9:].mean(1),
                avg * direction,
                avg * first,
                avg * distance,
                avg * z["active"],
                span * direction,
                span * distance,
                soon * direction,
            ]
        )

    def usable(ray, wait):
        live = np.where((wait[:, None] <= H) & (H > 0), ray, 0)
        span = lengths(live > 0) / 64
        opening = np.where(live > 0, H, 80).min(1) / 80
        avg = live[:, 1:].mean(1)
        covered = (live > 0).sum(1)
        return np.column_stack(
            [
                avg,
                opening,
                span,
                span * direction,
                avg * direction,
                avg * first,
                avg * distance,
                opening * direction,
                live[:, 1:5].mean(1),
                live[:, 5:9].mean(1),
                live[:, 9:].mean(1),
                covered > 0,
                covered >= 4,
                covered >= 8,
            ]
        )

    def add(now, extra):
        return np.r_[now, design.shape[1] + np.arange(extra.shape[1])]

    design = full
    for name, ray in bank.items():
        new = raw(ray)
        idx = add(keys["clock"], new)
        design = np.column_stack([design, new])
        if name == "current":
            keys["duration"] = idx
        effective = usable(ray, timing["delay"])
        key = "ready" if name == "current" else name
        keys[key] = add(idx, effective)
        design = np.column_stack([design, effective])
    for name, wait in [
        ("peer", timing["peer"]),
        ("swapped", timing["same"]),
        ("lag", timing["late"]),
        ("loaded", np.where(timing["chosen"], 0, 999)),
        ("plus16", timing["delay"] + 16),
        ("turn", np.maximum(timing["delay"], (timing["angle"] - 5).clip(0) / 3.5)),
    ]:
        effective = usable(bank["current"], wait)
        keys[name] = add(keys["duration"], effective)
        design = np.column_stack([design, effective])
    return design, keys


def law(x, cols, y, cv):
    r = np.arange(len(x))
    state = y["dead"].astype(int) + y["ally"] * 2
    labels = dict(y, both=y["dead"] & y["ally"], event=y["shot"] | y["named"])
    labels.update({"cell" + str(k): (state == k) & y["swing"] for k in range(4)})
    direct = ar.fit(x, cols, np.column_stack(list(labels.values())), cv, r)
    raw = {key: {name: v[:, i] for name, v in direct.items()} for i, key in enumerate(labels)}
    for_price = {"ray": "next", "next": "ready", "control": "duration", "wrong": "swapped"}
    small = {k: {name: entry[which] for name, which in for_price.items()} for k, entry in raw.items()}
    e.prices(cv, x, labels, small)
    for key, val in small["win"].items():
        if key not in for_price:
            raw["win"]["price_" + key] = val
    keep = ("ready", "duration", "loaded", "clock", "next", "swapped", "turn")
    index = np.unique(np.concatenate([cols[k] for k in keep]))
    sub = {k: np.searchsorted(index, cols[k]) for k in keep}
    cond = ar.fit(x[:, index], sub, y["named"][:, None], (cv[0] & labels["event"], cv[1]), r)
    for key, p in cond.items():
        raw["named"]["gate_" + key] = p[:, 0] * raw["event"][key]
    return raw


def scopes(z, t, bank):
    open_ = bank["current"] > 0
    usable = open_ & (t["delay"][:, None] <= H) & (H > 0)
    span = lengths(usable)
    seen = lengths(open_[:, 1:])
    delayed = t["chosen"] & (t["delay"] > 1)
    return dict(
        all=np.ones(len(span), bool),
        exposed=z["exposure"],
        hidden=~z["exposure"],
        direct=z["age"] == 0,
        stable=t["chosen"] & (t["delay"] <= 1),
        locked=~t["chosen"],
        delayed=delayed,
        slow=delayed & (t["delay"] > 8),
        waiting=~t["chosen"] | delayed,
        early=delayed & (span > 0),
        expired=delayed & (seen > 0) & (span == 0),
        absent=seen == 0,
        brief=(seen > 0) & (seen <= 8),
        long=seen >= 24,
        short=(span > 0) & (span <= 8),
        wide=span >= 24,
        strong=span > 0,
        held=t["chosen"] & (span > 0),
        match=t["chosen"] & (seen > 0),
        timely=z["peer"] != z["b"],
        hidden_wide=(span >= 24) & ~z["exposure"],
    )


def observations(rows, frame, z, y, masks, t):
    for name, mask in masks.items():
        if mask.sum() < 10:
            continue
        cols = ("lasting", "clear16", "shot16", "shot", "hit16", "named", "dead", "swing", "ally", "win")
        matrix = np.column_stack([y[k] for k in cols])[mask]
        ci = c.intervals(frame.iloc[mask], np.ones(mask.sum()), matrix)
        for i, key in enumerate(cols):
            rows.append(
                dict(
                    split="observed",
                    scope=name,
                    task=key,
                    model="rate",
                    n=mask.sum(),
                    rounds=len(np.unique(z["r"][mask])),
                    positive=matrix[:, i].sum(),
                    observed=matrix[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                    series_n=ci["series_n"][i],
                )
            )
    m = t["valid"] & (t["delay"] > 1)
    premature = (z["shot"] + 1 < t["delay"]) & m
    rows.append(
        dict(
            split="observed",
            scope="delayed",
            task="premature",
            model="rate",
            n=m.sum(),
            positive=premature.sum(),
            observed=premature.sum() / max(m.sum(), 1),
        )
    )


def audit(rows, frame, z, y, raw, masks):
    for task in ("shot16", "hit16", "named"):
        for model in ("ready", "duration", "next", "gate_ready") if task == "named" else ("ready", "next"):
            p = raw[task][model]
            t = z["shot"] if task == "shot16" else z["fire"]
            for tag in ("all", "hidden", "delayed"):
                for cut in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                    take = np.flatnonzero(masks[tag] & (p >= cut))
                    ix = take[np.unique(z["r"][take], return_index=True)[1]]
                    if len(ix) < 20:
                        continue
                    hit = y[task][ix]
                    lag = t[ix[hit]] / 64
                    band = c.intervals(frame.iloc[ix], np.ones(len(ix)), hit[:, None])
                    rows.append(
                        dict(
                            split="alert",
                            scope=tag,
                            task=task,
                            model=model,
                            cut=cut,
                            n=len(ix),
                            rounds=len(np.unique(z["r"][masks[tag]])),
                            positive=hit.sum(),
                            miss=(~hit).sum(),
                            forecast=p[ix].mean(),
                            observed=hit.mean(),
                            lead=np.median(lag) if len(lag) else None,
                            series_low=band["series_low"][0],
                            series_high=band["series_high"][0],
                        )
                    )
            for b in range(6):
                m = np.digitize(p, [0.05, 0.1, 0.2, 0.3, 0.5]) == b
                if m.sum() < 10:
                    continue
                rows.append(
                    dict(
                        split="calibration",
                        scope="all",
                        task=task,
                        model=model,
                        cut=b,
                        n=m.sum(),
                        positive=y[task][m].sum(),
                        forecast=p[m].mean(),
                        observed=y[task][m].mean(),
                    )
                )


def examples(z, frame, bank, t, items, masks, y, raw):
    p = raw["named"]["ready"]
    for name in ("hidden_wide", "early", "expired", "short", "all"):
        for good in (True, False):
            m = masks[name] & (y["named"] == good)
            if not m.any():
                continue
            score = p - raw["named"]["duration"] if good else p
            q = np.flatnonzero(m)[score[m].argmax()]
            row = frame.iloc[q]
            print(
                "case",
                name,
                good,
                row.pair,
                row["map"],
                row["round"],
                z["tick"][q],
                "J V B",
                z["j"][q],
                z["v"][q],
                z["b"][q],
                "age",
                z["age"][q],
                "item",
                items[q, z["b"][q]],
                "wait",
                t["delay"][q],
                "open",
                "".join(str(int(v * 4)) for v in bank["current"][q]),
                "visible",
                "".join(str(int(v)) for v in z["seen"][q]),
                "shot",
                z["shot"][q],
                "hit",
                z["fire"][q],
                "p",
                *[round(raw["named"][k][q], 4) for k in ("next", "duration", "ready", "gate_ready")],
                "win",
                y["win"][q],
            )


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    rays = traces(frame, z)
    timing = readiness(z, stats, items)
    xx, keys = features(x, cols, z, timing, rays)
    masks = scopes(z, timing, rays)
    print("shape", xx.shape, "n", {k: t.sum().item() for k, t in masks.items()})
    rows = []
    observations(rows, frame, z, y, masks, timing)
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        raw = law(xx, keys, y, cv)
        print(s, round(time.monotonic() - start, 1))
        for task in (
            "lasting",
            "clear16",
            "clear32",
            "hit16",
            "shot16",
            "shot32",
            "hit32",
            "shot",
            "named",
            "swing",
            "dead",
            "ally",
            "win",
        ):
            choice = {"named": ["ready", "gate_ready", "duration"], "win": ["price_motion_next", "ready"]}.get(
                task, ["ready"]
            )
            c.assess(rows, z, frame, s, task, y[task], raw[task], choice)
            if s != "strict":
                continue
            print("score", task, {k: round(float(np.mean((p - y[task]) ** 2)), 6) for k, p in raw[task].items()})
            if task not in ("named", "shot16", "hit16", "shot", "lasting"):
                continue
            for key in ("hidden", "delayed", "slow", "waiting", "locked", "early", "match", "direct", "exposed"):
                m = masks[key]
                if m.sum() < 20:
                    continue
                values = {
                    k: p[m]
                    for k, p in raw[task].items()
                    if k
                    in ("next", "duration", "loaded", "swapped", "ready", "clock", "peer", "gate_ready", "turn", "back")
                }
                c.assess(rows, dict(r=z["r"][m]), frame.iloc[m], s, task + "_" + key, y[task][m], values, ["ready"])
        if s == "strict":
            examples(z, frame, rays, timing, items, masks, y, raw)
            audit(rows, frame, z, y, raw, masks)
    pd.DataFrame(rows).to_csv(dest, index=False, float_format="%.10f")
    print("time", round(time.monotonic() - start, 1))


def study(world, frame, z, x, cols, y, stats, items):
    evaluate(world, frame, z, x, cols, y, stats, items, FILE)
    fresh = sample()
    for key in ("r", "tick", "b", "v", "j", "pos"):
        np.testing.assert_array_equal(z[key], fresh[2][key])
    evaluate(*fresh, stats.copy(), items.copy(), REPORT)
    assert filecmp.cmp(REPORT, FILE, shallow=False)
    print("verified")


def main():
    pack = sample()
    stats, items = weapons(pack[1], pack[2])
    study(*pack, stats, items)


if __name__ == "__main__":
    main()
