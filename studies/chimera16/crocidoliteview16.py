"""Crocidolite. Can friendly cues predict which way a rival shifts?

Development spectator study only. Reuse Akaganeite's cohort of quiet
responders after a nearby friendly shooter's death by the sole rival
estimated on that teammate's screen at impact. Read 16 ticks after the
first regular four-tick checkpoint on or after death. Require both
responder and killer alive, open round and no measured screen to that
killer yet by the responder. One row per responder and death. Spectator
labels select the cohort. None of these models can trigger player
advice. No rival location, motion or identity is a forecast input.

At 16, 32 and 64 ticks beyond the reading, split the killer's death or
round end from two spatial tasks among those still alive. No filter on
responder survival. Axis is horizontal and perpendicular to the fallen
ally's last measured gaze. Plus points 90 degrees counterclockwise in
map coordinates. Move is displacement from the reading of at least
24 units along this axis in either direction. Probe asks whether the
rival's eye is within 64 units of any of eight points displaced by 64
units along the positive or negative axis from the Akaganeite ray,
at 96 through 1800 units along that ray. The two banks are disjoint
apart from potential tangency. The probes are geometric proxies. A
positive does not establish visibility. Labels only use exact samples.
Closed is death or round end before the horizon or death at it.

First predict open from Multi, the Ferberite public and friendly
features including movement, projected openings and coarse estimated
gunfire. Predict an event given open from Multi and absolute directional
features. Both gates are shared across directional comparisons. Among
events, predict positive versus negative with mirrored ridge logistics,
forcing equal odds when cues are symmetric. Joint scores average Brier
for two unconditional signed events. Alive uses conditional probabilities
among living rivals in open rounds. Direction is a selection diagnostic
given an event. Coin splits the event probability equally both ways.
Primary is Full against Coin for Move joint Brier at 32 ticks.
After observing overconfidence, Ridge triples shrinkage in scale
(divides non-intercept design columns by three, equivalent to nine
times the penalty) in all gates and the sign model at 32 ticks.
Ridge_coin keeps these new gates and splits directions equally.
These are exploratory. Lead is to endpoint, not onset.

Opening and Opposite compare observed signed outcomes at 32 ticks
to the bank with more new wall- and smoke-clear shared points at
that horizon. Exclude ties and non-events, including early deaths.
Toward and Away instead use the side occupied by the responder at
reading, without regard for depth. Compare all sampled sight within
a second against sight onset strictly after tick 32. Clean removes
any earlier sight and requires the responder still alive at tick
32. Death selects a different population. Contrasts are descriptive
case mixes, not estimates of effects. Their intervals resample whole
series, recomputing both group means. Pair counts compare responders
at the same death and reading with opposite signing relative to
the projected opening.

Wall uses signed lateral position and velocity of the responder, wall
and smoke clearance to the banks, and projected shared coverage at 32
ticks with yaw frozen. Tracking adds recent angular changes of the
fallen ally, including changes before impact. Aim adds alignment and
range changes toward lateral banks across living allies over the last
16 ticks. Full adds angular contrasts using Ramsdellite's anonymous
gunfire sectors over the preceding 32 ticks, with suppression by nearby
friendly fire in each bin. Old substitutes reports from 16 ticks earlier.
Borrow applies all current bearings at the responder. No_track removes
the fallen shooter's turns. Flip reverses Full's held predictions.
Carry predicts current side among current Probe events and uses those
side odds for future Probe among the same held rows. All methods share
the same future open and occurrence gates except as noted.

At 32 ticks, Direct augments Multi with direction indicators oriented
toward the responder and pooled absolute contrasts. Stage instead adds
predicted signed movement and probe probabilities, multiplied by
directional geometry and alignment. No held future enters either fit.
Scores used in fitting Stage are in-sample within the training fold.
Line requires a measured same-rival screen in the next second. Ordered
requires a first shot strictly after sight by at most 32 ticks in that
second. Hit, trade and survival use 96 ticks from death or earlier round
end. Win per responder. All secondary comparisons exploratory. Strict
excludes both teams, event and map. Teams allows map. Maps excludes
only map. Paired intervals use 5000 fixed-fit series resamples. Alerts
keep first threshold crossing then highest score per round. Lead in
seconds is to sampled endpoint for spatial outcomes. Examples report
impact tick, one-based slots and offsets at 64 Hz. Demo estimates cannot
establish perception, communication or causality.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from akaganeiteview16 import (
    DIST,
    OUT,
    TriangleMesh,
    angle,
    bootstrap,
    clouds,
    eye,
    first,
    folds,
    history,
    load,
    logits,
    norm,
    paths,
    pose,
    prepare,
    ray,
    read,
    render,
    rtcore_scene,
    scale,
    visibility,
)
from scipy.special import expit

FILE = OUT / "crocidoliteview.csv"
HORIZONS = (16, 32, 64)
GOALS = ("line", "ordered", "safe", "hit", "trade", "survive", "win")
TASKS = ("move", "probe")


def data():
    d, t, y, main, *_ = prepare()
    z = read()
    bank = history(t, z)
    raw = load()[3]
    guns = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    del raw
    at = t["when"]
    who = t["i"]
    n = len(at)
    r = np.arange(n)
    now = pose(bank, t, at, who)
    prior = pose(bank, t, at - 12, who)
    start = eye(now)
    speed = (start - eye(prior)) * 64 / 12
    last = t["clock"] - 4
    ally = pose(bank, t, last, t["j"])
    heading = ray(ally)
    yaw = np.deg2rad(ally[:, 3])
    axis = np.c_[-np.sin(yaw), np.cos(yaw), np.zeros(n)]
    sponsor = eye(ally)
    central = sponsor[:, None] + heading[:, None] * DIST[None, :, None]
    pair = central[:, None] + axis[:, None, None] * np.array([64.0, -64.0])[None, :, None, None]
    # Each side uses the same frozen projected responder path at +32 ticks.
    f = d.iloc[t["r"]].reset_index(drop=True)
    f["seconds"] = main[:, 4]
    smoke = clouds(f)
    screens = np.zeros((n, 2, 3, len(DIST)), bool)
    for name, ix in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        future = paths(scene, start[ix], speed[ix])[:, 3]
        origins = np.stack([sponsor[ix], start[ix], future], 1)
        for k in range(2):
            screens[ix, k] = visibility(scene, smoke, ix, pair[ix, k], origins)
        del mesh, scene, tri
    available = screens[:, :, 0]
    projected = available & screens[:, :, 2]
    new = projected & ~screens[:, :, 1]
    t["passage"] = new.any((1, 2))
    t["gap"] = new[:, 0].sum(1) - new[:, 1].sum(1)
    lateral = ((start - sponsor) * axis).sum(1)
    t["sign"] = np.where(lateral >= 0, 1.0, -1.0)

    def contrast(value):
        delta = value[:, 0].astype(float) - value[:, 1].astype(float)
        return np.c_[delta[:, :4].mean(1), delta[:, 4:].mean(1), delta.max(1) + delta.min(1)]

    wall = np.c_[
        np.tanh(lateral / 320),
        np.tanh((speed * axis).sum(1) / 160),
        (ray(now) * axis).sum(1),
        contrast(available),
        contrast(available & screens[:, :, 1]),
        contrast(projected),
        contrast(new),
    ]

    def rotation(offset):
        turn = np.deg2rad(ally[:, 3] - pose(bank, t, offset, t["j"])[:, 3])
        return np.c_[np.sin(turn), np.tanh(10 * np.sin(turn)) * np.maximum(np.cos(turn), 0)]

    # Closest earlier regular pose or the pre-impact sample.
    tracking = np.column_stack([rotation(np.where(last >= lag, last - lag, -16)) for lag in (4, 12, 24)])
    tracking = np.c_[tracking, rotation(np.zeros(n, int)), rotation(np.full(n, -16))]
    live = bank["x"][r, bank["off"].searchsorted(at)]
    valid = (np.arange(10)[None] // 5 == t["side"][:, None]) & (live[:, :, 5] > 0)
    assert (valid[r, who]).all()
    current = np.zeros((n, 2, 8, 2))
    earlier = np.zeros_like(current)
    audio = {k: np.zeros((n, 2, 8, 2)) for k in ("own", "peer", "old_own", "old_peer", "borrow")}
    for j in range(5):
        slot = t["side"] * 5 + j
        enabled = valid[r, slot]
        if not enabled.any():
            continue
        listener = np.where(enabled, slot, who)
        own = enabled & (slot == who)
        other = enabled & ~own
        for k, h in enumerate((at, at - 16)):
            state = pose(bank, t, h, listener)
            source = eye(state)
            vec = pair - source[:, None, None]
            dist = norm(vec).clip(1)
            dot = (vec * ray(state)[:, None, None]).sum(3) / dist
            weight = np.exp(-dist / 900) * enabled[:, None, None]
            (current if k == 0 else earlier)[:] += np.stack([weight, weight * np.exp(20 * (dot.clip(-1, 1) - 1))], 3)
            _, reports = render(bank, guns, t, h, listener, False)
            on, az = reports["all"]

            def align(position, pair=pair, on=on, az=az):
                q = angle(pair - position[:, None, None])
                agreement = np.cos(np.deg2rad(q[:, :, :, None] - az[:, None, None]))
                score = np.exp(12 * (agreement - 1)) * on[:, None, None]
                return np.stack([score[:, :, :, :2].max(3), score[:, :, :, 2:].max(3)], 3)

            heard = align(source)
            prefix = "old_" if k else ""
            audio[prefix + "own"] += heard * own[:, None, None, None]
            audio[prefix + "peer"] += heard * other[:, None, None, None]
            if k == 0:
                audio["borrow"] += align(start) * other[:, None, None, None]

    def compress(a):
        return np.c_[contrast(a[:, :, :, 0]), contrast(a[:, :, :, 1])]

    aim = np.c_[compress(current), compress(current - earlier)]
    cues = {k: compress(v) for k, v in audio.items()}
    sound = np.c_[cues["own"], cues["peer"]]
    basis = np.c_[wall, tracking, aim]
    x = dict(
        wall=wall,
        tracking=np.c_[wall, tracking],
        aim=basis,
        full=np.c_[basis, sound],
        old=np.c_[basis, cues["old_own"], cues["old_peer"]],
        borrow=np.c_[basis, cues["own"], cues["borrow"]],
        no_track=np.c_[wall, aim, sound],
    )
    assert all(np.isfinite(a).all() for a in x.values())
    # Spectator-only targets. Hidden positions never enter any predictor.
    begin = eye(pose(bank, t, at, t["opponent"]))
    labels = {}
    for horizon in (0, *HORIZONS):
        h = at + horizon
        opp = pose(bank, t, h, t["opponent"])
        open_game = (t["remaining"] >= h) & (t["foe_loss"] > h)
        assert (opp[open_game, 5] > 0).all()
        drift = ((eye(opp) - begin) * axis).sum(1)
        close = norm(pair - eye(opp)[:, None, None]).min(2) <= 64
        assert not close[open_game].all(1).any()
        sign = close[:, 0].astype(int) - close[:, 1].astype(int)
        move = np.sign(drift).astype(int) * (np.abs(drift) >= 24)
        labels[horizon] = dict(
            alive=open_game,
            move=move * open_game,
            probe=sign * open_game,
            drift=drift,
            closed_by_death=(t["foe_loss"] <= np.minimum(h, t["remaining"])),
        )
        print(
            "horizon",
            horizon,
            "open",
            open_game.sum(),
            "move/probe",
            [(int((labels[horizon][k] > 0).sum()), int((labels[horizon][k] < 0).sum())) for k in TASKS],
            flush=True,
        )
    return d, t, y, main, x, labels


def reflected(x, mask, target, divisor=1):
    # Add a sign-reversed copy of every training event to keep exact symmetry.
    scale = np.sqrt((x[mask] ** 2).mean(0)).clip(0.02)
    v = np.clip(1.5 * x / scale, -8, 8) / divisor
    a = v[mask]
    b = (target[mask] > 0).astype(float)
    design = np.c_[np.ones(2 * len(a)), np.r_[a, -a]]
    weights = logits(design, np.r_[b, 1 - b][:, None], steps=18)
    assert abs(float(weights[0, 0])) < 1e-6
    return expit(v @ weights[1:, 0])


def fit(d, t, y, main, x, labels):
    group, cv = folds(d, t["r"])
    downstream = np.column_stack([y[k] for k in GOALS]).astype(float)
    results = {}
    common = np.c_[main, np.abs(x["full"])]
    direct = np.c_[common, x["full"] * t["sign"][:, None]]
    now = labels[0]["probe"]
    for split, parts in cv.items():
        for horizon in HORIZONS:
            if split != "strict" and horizon != 32:
                continue
            lab = labels[horizon]
            alive = lab["alive"]
            outcome = np.column_stack([lab[k] for k in TASKS])
            rows = {}
            for a, b in parts:
                tr, te = a[group], b[group]
                assert not (tr & te).any()

                def store(key, val, te=te, rows=rows):
                    assert len(val) == len(te)
                    bank = rows.setdefault(key, np.full(val.shape, np.nan))
                    assert np.isnan(bank[te]).all()
                    bank[te] = val[te]

                def estimate(features, target, mask, divisor=1):
                    z, w = scale(features, mask, ~mask)
                    z[:, 1:] /= divisor
                    w[:, 1:] /= divisor
                    weights = logits(z, target[mask].astype(float), steps=22)
                    p = np.empty(target.shape, float)
                    p[mask] = expit(z @ weights)
                    p[~mask] = expit(w @ weights)
                    return p

                gate = estimate(main, alive[:, None], tr)
                event = estimate(common, outcome != 0, tr & alive)
                store("alive", gate)
                store("event", event)
                coin = np.full_like(event, 0.5)
                store("coin", coin)
                for name, matrix in x.items():
                    if name in ("old", "borrow") and (horizon != 32 or split != "strict"):
                        continue
                    predicted = np.column_stack([reflected(matrix, tr & (target != 0), target) for target in outcome.T])
                    store(name, predicted)
                    if name == "full":
                        full = predicted
                store("flip", 1 - full)
                carry = coin.copy()
                carry[:, 1] = reflected(x["full"], tr & (now != 0), now)
                store("carry", carry)
                if horizon == 32:
                    store("ridge_alive", estimate(main, alive[:, None], tr, 3))
                    store("ridge_event", estimate(common, outcome != 0, tr & alive, 3))
                    store("ridge_coin", coin)
                    store(
                        "ridge",
                        np.column_stack([reflected(x["full"], tr & (target != 0), target, 3) for target in outcome.T]),
                    )
                    signed = (2 * full - 1) * gate * event
                    geometry = np.c_[t["sign"], t["gap"] / 8, x["wall"][:, [0, 1, 2]]]
                    oriented = (signed[:, :, None] * geometry[:, None, :]).reshape(len(tr), -1)
                    stage = np.c_[main, gate, gate * event, oriented]
                    comparison = np.c_[main, gate, gate * event]
                    for name, value in dict(multi=main, direct=direct, stage=stage, unsigned=comparison).items():
                        store(name, estimate(value, downstream, tr))
            assert all(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() for p in rows.values())
            results[split, horizon] = rows
            m = outcome[:, 0] != 0
            print(
                split,
                horizon,
                "movers",
                m.sum(),
                "correct",
                {
                    k: int(((rows[k][m, 0] > 0.5) == (outcome[m, 0] > 0)).sum())
                    for k in ("wall", "tracking", "aim", "no_track", "full")
                },
                flush=True,
            )
    return results


def comparisons(d, t, y, labels, result, rows):
    r = t["r"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    groups = dict(
        all=r >= 0, first=fst, passage=t["passage"], project=t["project"], t=t["side"] == 0, ct=t["side"] == 1
    )
    tests = (
        ("full", "coin"),
        ("tracking", "wall"),
        ("aim", "tracking"),
        ("full", "aim"),
        ("full", "wall"),
        ("full", "old"),
        ("full", "borrow"),
        ("full", "no_track"),
        ("full", "flip"),
        ("full", "carry"),
        ("ridge", "ridge_coin"),
        ("ridge", "full"),
    )
    for h in HORIZONS:
        lab = labels[h]
        live = lab["alive"]
        for j, k in enumerate(TASKS):
            side = lab[k]
            event = side != 0
            same = side * t["sign"] > 0
            across = side * t["sign"] < 0
            toward = side * t["gap"] > 0
            away = side * t["gap"] < 0
            before = labels[0][k]
            desc = dict(
                all=r >= 0,
                live=live,
                death=lab["closed_by_death"],
                end=~live & ~lab["closed_by_death"],
                event=event,
                toward=same,
                away=across,
                neutral=live & ~event,
                opening=toward,
                opposite=away,
            )
            if k == "probe":
                desc.update(
                    stay=event & (side == before),
                    switch=event & (before * side < 0),
                    enter=event & (before == 0),
                    leave=live & ~event & (before != 0),
                    gone=~live & (before != 0),
                )
            for name, m in desc.items():
                rows.append(
                    dict(
                        kind="counts",
                        horizon=h,
                        target=k,
                        scope=name,
                        n=m.sum(),
                        rounds=len(np.unique(r[m])),
                        positive=(side[m] > 0).sum(),
                        negative=(side[m] < 0).sum(),
                        **{key: y[key][m].sum() for key in GOALS},
                    )
                )
            for scope, g in groups.items():
                if h != 32 and scope != "all":
                    continue
                for kind, mask in (("joint", g), ("alive", g & live), ("direction", g & event)):
                    if scope != "all" and kind == "alive":
                        continue
                    if mask.sum() < 20:
                        continue
                    ci = bootstrap(d, r[mask])
                    target = np.column_stack([side[mask] == 1, side[mask] == -1]).astype(float)
                    for (split, horizon), p in result.items():
                        if h != horizon or (split != "strict" and scope != "all"):
                            continue

                        def law(key, p=p, j=j, kind=kind, mask=mask):
                            prefix = "ridge_" if key.startswith("ridge") else ""
                            rate = np.ones(mask.sum())
                            if kind != "direction":
                                rate *= p[prefix + "event"][mask, j]
                            if kind == "joint":
                                rate *= p[prefix + "alive"][mask, 0]
                            positive = p[key][mask, j]
                            return np.c_[rate * positive, rate * (1 - positive)]

                        for model, ref in tests:
                            if model not in p or ref not in p or (ref == "carry" and k != "probe"):
                                continue
                            if scope != "all" and ref not in ("coin", "aim", "wall"):
                                continue
                            values = law(model)
                            a = ((values - target) ** 2).mean(1)
                            b = ((law(ref) - target) ** 2).mean(1)
                            right = ((values[:, 0] - values[:, 1]) * side[mask] > 0).sum()
                            rows.append(
                                dict(
                                    kind=kind,
                                    horizon=h,
                                    scope=scope,
                                    target=k,
                                    split=split,
                                    model=model,
                                    ref=ref,
                                    n=mask.sum(),
                                    score=a.mean(),
                                    base=b.mean(),
                                    pred=values.max(1).mean(),
                                    hits=right,
                                    observed=right / mask.sum(),
                                    events=event[mask].sum(),
                                    **ci(b - a),
                                )
                            )
    for name, m in groups.items():
        ci = bootstrap(d, r[m])
        for (split, h), p in result.items():
            if h != 32 or (split != "strict" and name != "all"):
                continue
            for method, ref in (("stage", "multi"), ("stage", "direct"), ("stage", "unsigned"), ("direct", "multi")):
                for j, target in enumerate(GOALS):
                    if name not in ("all", "first", "passage") and target not in ("line", "trade", "win"):
                        continue
                    a = (p[method][m, j] - y[target][m]) ** 2
                    b = (p[ref][m, j] - y[target][m]) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            horizon=h,
                            scope=name,
                            target=target,
                            split=split,
                            model=method,
                            ref=ref,
                            n=m.sum(),
                            score=a.mean(),
                            base=b.mean(),
                            pred=p[method][m, j].mean(),
                            observed=y[target][m].mean(),
                            **ci(b - a),
                        )
                    )


def calls(d, t, y, labels, p, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    lab = labels[32]
    for j, key in enumerate(TASKS):
        for method in ("wall", "full", "ridge"):
            prob = p[method][:, j]
            side = np.where(prob >= 0.5, 1, -1)
            prefix = "ridge_" if method == "ridge" else ""
            q = p[prefix + "alive"][:, 0] * p[prefix + "event"][:, j] * np.maximum(prob, 1 - prob)
            hits = side == lab[key]
            for lo, hi in pairwise((0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 1.01)):
                use = (q >= lo) & (q < hi)
                if use.any():
                    rows.append(
                        dict(
                            kind="bin",
                            target=key,
                            model=method,
                            cut=lo,
                            n=use.sum(),
                            pred=q[use].mean(),
                            observed=hits[use].mean(),
                        )
                    )
            for cut in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
                idx = first(r, clock, q, q >= cut)
                if not len(idx):
                    continue
                success = hits[idx]
                rows.append(
                    dict(
                        kind="call",
                        target=key,
                        model=method,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=success.sum(),
                        miss=(~success).sum(),
                        opposite=(lab[key][idx] * side[idx] < 0).sum(),
                        quiet=(lab["alive"][idx] & (lab[key][idx] == 0)).sum(),
                        closed=(~lab["alive"][idx]).sum(),
                        pred=q[idx].mean(),
                        observed=success.mean(),
                        lead=0.5,
                        **{name: y[name][idx].sum() for name in GOALS},
                    )
                )
                if method != "full" or cut != 0.3:
                    continue
                for name, ok in dict(
                    trade=hits & y["trade"] & y["ordered"],
                    reply=hits & y["ordered"] & y["survive"],
                    miss=side * lab[key] < 0,
                    stayed=lab["alive"] & (lab[key] == 0),
                    closed=~lab["alive"],
                ).items():
                    sample = idx[ok[idx]]
                    if not len(sample):
                        continue
                    a = sample[np.argmax(q[sample])]
                    ex = d.iloc[r[a]]
                    print(
                        "example",
                        key,
                        name,
                        ex.pair,
                        ex["map"],
                        ex["round"],
                        int(t["tick"][a]),
                        "CT" if t["side"][a] else "T",
                        t["j"][a] % 5 + 1,
                        t["i"][a] % 5 + 1,
                        "pred",
                        int(side[a]),
                        round(q[a], 4),
                        "actual",
                        int(lab[key][a]),
                        "drift",
                        round(float(lab["drift"][a]), 2) if lab["alive"][a] else None,
                        {k: int(t[k][a]) for k in ("death", "when", "line", "answer", "foe_loss", "loss")},
                        {k: int(y[k][a]) for k in ("ordered", "trade", "survive", "win")},
                        flush=True,
                    )


def contrast(d, t, y, labels, rows):
    r = t["r"]
    lab = labels[32]
    code = (r * 10 + t["j"]) * 10**7 + t["tick"] + t["when"]
    _, series = np.unique(d.series.to_numpy()[r], return_inverse=True)
    size = series.max() + 1
    rng = np.random.default_rng(160418)
    draws = rng.multinomial(size, np.ones(size) / size, 5000)

    def total(weight):
        return np.bincount(series, weight, minlength=size)

    after = t["line"] > t["when"] + 32
    clean = after & (t["loss"] > t["when"] + 32)
    values = dict(
        line=y["line"],
        before=y["line"] & ~after,
        after=y["line"] & after,
        ordered=y["ordered"],
        trade=y["trade"],
        win=y["win"],
    )
    for task in TASKS:
        for group, reference in dict(opening=t["gap"], toward=t["sign"]).items():
            signed = lab[task] * reference
            for scope, mask in dict(all=r >= 0, clean=clean).items():
                a = (signed > 0) & mask
                b = (signed < 0) & mask
                pairs = np.intersect1d(code[a], code[b])
                if min(a.sum(), b.sum()) < 5:
                    continue
                count_a = draws @ total(a)
                count_b = draws @ total(b)
                ok = (count_a > 0) & (count_b > 0)
                for target, v in values.items():
                    first = (draws @ total(a & v))[ok] / count_a[ok]
                    second = (draws @ total(b & v))[ok] / count_b[ok]
                    lo, hi = np.quantile(first - second, [0.025, 0.975])
                    rows.append(
                        dict(
                            kind="contrast",
                            scope=scope,
                            model=group,
                            target=target,
                            ref=task,
                            n=a.sum(),
                            other=b.sum(),
                            hits=(a & v).sum(),
                            other_hits=(b & v).sum(),
                            pairs=len(pairs),
                            score=v[a].mean(),
                            base=v[b].mean(),
                            gain=v[a].mean() - v[b].mean(),
                            low=lo,
                            high=hi,
                        )
                    )


def main():
    d, t, y, main, x, labels = data()
    result = fit(d, t, y, main, x, labels)
    rows = []
    comparisons(d, t, y, labels, result, rows)
    calls(d, t, y, labels, result["strict", 32], rows)
    contrast(d, t, y, labels, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "target", "horizon", "model", "ref", "split", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind in ('joint','direction') and horizon==32 and scope=='all' and split=='strict' and model=='full'")[
            ["kind", "target", "ref", "score", "base", "hits", "n", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
