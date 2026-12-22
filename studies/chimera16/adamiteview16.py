"""Adamite. Which first replies leave a helper exposed to a second rival?

Development only. Use Roselite's first estimated anonymous contact after
a teammate is injured, including fatal injury. Each helper has at most
one onset per round after a quiet half second. Two overlapping analyses.

Shot is retrospective. Align each helper's first discharge in the next
24 ticks to the last strictly earlier pose on the eight-tick grid.
One pose per shooter, between 1 and 8 ticks before firing. Death is
through 32 ticks after firing or earlier round end. Reading time thus
depends on a future discharge. Never treat this as a live alert.
Fixed reads eight ticks after onset in the full alive, active, unfired
population, including players who never shoot. Forecast first discharge
in the next eight ticks, death by 40 ticks after reading or round end,
and first shot with damage to the original visible contact on the shot
tick and survival (secure). Trade requires first-shot gun kill on that
contact strictly after its gun kill on the wounded teammate. By_other
and by_front count gun deaths from another rival and the original one,
respectively. Assist denotes any gun damage from another teammate to
the original rival after reading through the deadline and strictly
before helper death. Return requires that the ally who damages the
rival has the rival on screen at reading. Watch_kill attributes a
death to a rival other than the original contact that had the helper
on screen at reading. A shot can harm a different rival. Same-tick ordering and
intention cannot be determined. Keep the two analyses separate.

Friendly forecasts control public counts, friendly health, movement,
equipment, anonymous estimated screens, own 3D centering, injury,
nearby friendly reports and timing. Peer adds living teammates' gaze
and anonymous sight. Proxy matches another friendly's anonymous five
degree contact bearing to nine ranges along the helper's current
anonymous contact bearing within eight degrees as in Wollastonite.
Stale uses earlier reports, Rotate displaces teammate bearings by
45 degrees. Audio adds Scorodite helper step and shot directions to
Proxy. Estimated visibility, audibility and teammate information are
demo approximations and do not imply perception or communication.

Spectator models use exact target membership and opposing screens for
offline diagnosis only. Shared requires both helper and at least one
ally to see the original contact at reading. Front means that original
rival has the helper on its estimated screen. Extra means a different
rival has the helper on screen. Split means both. Wide requires at
least 30 degrees between those two directions from the helper. Hidden
indicates at least one extra rival watching without reciprocal screen.
These are potential angles, not proof of fire. Compare extra exposure
on the same helper eight ticks earlier and on the nearest living
teammate at reading. The latter is zero if no one else is alive.
All screen estimates use static geometry, smoke, camera and flash.
No hidden participant state enters friendly forecasts or alert scores.

Stage estimates four combinations of shared and extra exposure using
training cases and Audio inputs only, normalizes their fitted
probabilities, then averages a common conditional model over all four
possibilities at test time. No held assignments enter this forecast.
Old_audio substitutes reports from onset. Step and Gun retain only
that sound channel. Opposing camera controls compare Front to earlier
sight of the same helper, sight of its nearest teammate and a simple
screen flag without angular error. The previous screens in
Stale are eight ticks older than reading.

Primary compare spectator Extra against Front for death among aligned
shooters. Also test anonymous matches for overlap and survival. Report
raw and Peer-residualized risks in exposed groups. Conditioning on a
shot or its outcome selects cases. Residuals are descriptive and do not
control all differences. Exclude teams, event and map for Strict.
Teams permits maps. Maps excludes only the map. Positive Brier gain
means lower error. Fixed forecasts, 5000 paired series resamples.
Keep earliest alert per round, highest score on ties. Absolute replay
ticks and one-based team slots. Exploratory, repeated team outcomes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from roseliteview16 import (
    OUT,
    TriangleMesh,
    bearing,
    body,
    bootstrap,
    clear,
    clouds,
    contacts,
    designs,
    direction,
    events,
    eye,
    first,
    folds,
    load,
    logits,
    norm,
    obscured,
    pool,
    read,
    rtcore_scene,
    sample,
    scale,
    views,
    window,
    wrap,
)
from scipy.special import expit
from seranditeview16 import camera
from wollastoniteview16 import RANGES, match, reports

FILE = OUT / "adamiteview.csv"
ROSTER = np.arange(10)[None, :]


def reverse(d, z, q, x):
    """Opponent cameras are confined to the spectator analysis."""
    r, now, j = (q[k] for k in ("r", "now", "j"))
    frame = d.iloc[np.tile(r, 2)].reset_index(drop=True)
    frame["seconds"] = (np.r_[now, now - 8] - np.tile(z["start"][r], 2)) / 64
    bank = clouds(frame)
    team = np.tile(j, 2)[:, None] // 5 == ROSTER // 5
    alive = x[:, :, 5] > 0
    valid = (alive & ~team)[:, :, None] & (alive & team)[:, None, :]
    raw = np.zeros_like(valid)
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        a, i, k = np.where(valid[idx])
        h = idx[a]
        p = eye(x[h, i])
        t = body(x[h, k])
        raw[h, i, k] = (clear(scene, p, t) | clear(scene, p, eye(x[h, k]))) & ~obscured(bank, h, p, t)
        del mesh, scene, tri
    return np.split(camera(x, raw), 2)


def measurements(d, z, b, q, base, audio, old_audio, view):
    r, j, u, who = (q[k] for k in ("r", "j", "u", "who"))
    w = np.arange(len(r))
    age = q["age"] + q["age_read"]
    k = age // 8
    pos = b["off"].searchsorted(age)
    now = b["x"][u, pos]
    old = b["x"][u, b["off"].searchsorted(age - 8)]
    sight = view[u, k]
    before = view[u, k - 1]
    allies = j[:, None] // 5 == ROSTER // 5
    mates = allies & (j[:, None] != ROSTER) & (now[:, :, 5] > 0)
    near = norm(now[:, :, :3] - now[w, j, None, :3])
    peer = np.where(mates, near, np.inf).argmin(1)
    has = mates.any(1)
    visible = sight.any(2)
    mine = visible[w, j]
    current = reports(now, sight, allies)
    prev = reports(old, before, allies)
    head, yaw, pitch = current
    own = direction(yaw[w, j], pitch[w, j])
    points = head[w, j, None, :] + own[:, None] * RANGES[None, :, None]
    on = mates & visible
    was = mates & before.any(2)
    peer_gap = abs(wrap(yaw - now[:, :, 3]))
    speed = norm(now[:, :, :2] - old[:, :, :2]) * 8
    peer_controls = np.c_[
        has,
        on.sum(1),
        was.sum(1),
        (on & was).sum(1),
        (on & (peer_gap <= 10)).sum(1),
        (on & (near <= 640)).sum(1),
        (on & (speed <= 60)).sum(1),
        (on & (now[:, :, 5] <= 35)).sum(1),
    ]
    peer_x = np.c_[base, peer_controls]

    def joined(report, active, rotate=0):
        ok, transverse, err = match(own, points, (*report, active & mine[:, None]), rotate)
        return np.c_[
            ok.any(1), ok.sum(1), (ok & transverse).any(1), (ok & (near <= 640)).any(1), np.exp(-err.min(1) / 8)
        ]

    overlap = joined(current, on)
    proxy = np.c_[peer_x, overlap]
    friendly = np.c_[proxy, audio]
    features = dict(
        base=base,
        peer=peer_x,
        proxy=proxy,
        rotated=np.c_[peer_x, joined(current, on, 45)],
        stale=np.c_[peer_x, joined(prev, was)],
        audio=friendly,
        old_audio=np.c_[proxy, old_audio],
        step=np.c_[proxy, audio[:, ::2]],
        gun=np.c_[proxy, audio[:, 1::2]],
    )

    # Everything below this point belongs to spectator diagnosis.
    reverse_now, reverse_old = reverse(d, z, q, np.concatenate([now, old]))
    same = sight[w, j, who]
    ally_view = sight[w, :, who] & mates
    shared = same & ally_view.any(1)
    actual_gap = abs(wrap(bearing(body(now[w, who, None, :]) - eye(now)) - now[:, :, 3]))
    partner = np.c_[same, shared, ally_view.sum(1), (ally_view & (actual_gap <= 10)).any(1)]
    matched = np.c_[friendly, partner]

    def exposure(data, matrix, player, enabled):
        watched = matrix[w, :, player] & enabled[:, None]
        front = watched[w, who]
        others = watched & (who[:, None] != ROSTER)
        toward = bearing(body(data[w, player, None, :]) - eye(data))
        gap = abs(wrap(toward - data[:, :, 3]))
        dial = bearing(body(data) - eye(data[w, player, None, :]))
        width = abs(wrap(dial - dial[w, who, None]))
        center = np.c_[front, front & (gap[w, who] <= 10), front * np.exp(-gap[w, who] / 10)]
        threat = np.c_[
            others.any(1),
            others.sum(1),
            (others & (gap <= 10)).any(1),
            (np.exp(-gap / 10) * others).max(1),
            front & others.any(1),
            front & (others & (width >= 30)).any(1),
        ]
        return center, threat, others

    current_front, threat, watch = exposure(now, reverse_now, j, w >= 0)
    earlier, past, _ = exposure(old, reverse_old, j, w >= 0)
    displaced, wrong, _ = exposure(now, reverse_now, peer, has)
    front = np.c_[matched, current_front]
    extra = watch.any(1)
    original = current_front[:, 0] > 0
    wide = threat[:, -1] > 0
    hidden = (watch & ~sight[w, j]).any(1)
    full = np.c_[front, threat]
    features.update(
        matched=matched,
        front=front,
        extra=full,
        earlier=np.c_[matched, earlier],
        displaced=np.c_[matched, displaced],
        screen=np.c_[matched, original],
        past=np.c_[front, past],
        wrong=np.c_[front, wrong],
        solo=np.c_[front, threat[:, 0]],
        no_match=np.c_[friendly, same, current_front, threat],
    )
    q.update(overlap=ally_view, watch=watch)
    flags = dict(
        aimed=current_front[:, 1] > 0,
        mate=has,
        any_ally=on.any(1),
        same=same,
        shared=shared,
        proxy=overlap[:, 0] > 0,
        front=original,
        extra=extra,
        split=original & extra,
        wide=wide,
        hidden=hidden,
        focused=threat[:, 2] > 0,
        past=past[:, 0] > 0,
    )
    return features, flags


def data():
    d, z = load()
    b = read()
    rows = []
    view, wall = views(d, z, b)
    t = events(z, b, contacts(d, z, b, view, rows))
    parts = []
    for delay in (0, 8, 16):
        q, s, x, a, m = sample(d, z, b, t, view, wall, delay, rows)
        baseline = designs(q, x, a, a)["aim"]
        n = x["stop"].shape[1]
        forms = dict(base=baseline, audio=x["audio"][:, n:], old=x["old"][:, n:])
        parts.append((q, s, forms, m))
    q, y, x, m = pool(parts)
    retain = y["shot"] | (q["age_read"] == 8)

    def subset(values):
        return {k: v[retain] for k, v in values.items()}

    q, y, x, m = map(subset, (q, y, x, m))
    x, flags = measurements(d, z, b, q, x["base"], x["audio"][:, :-1], x["old"][:, :-1], view)
    assert all(np.isfinite(f).all() for f in x.values())
    return d, z, rows, q, y, x, flags


def cohort(z, q, y, x, flags, kind):
    sub = y["shot"] if kind == "shot" else q["age_read"] == 8

    def choose(values):
        return {k: v[sub] for k, v in values.items()}

    q, y, x, m = map(choose, (q, y, x, flags))
    r, j, now, lag, who = (q[k] for k in ("r", "j", "now", "lag", "who"))
    assert len(np.unique(r * 10 + j)) == len(j)
    assert (lag > 0).all()
    if kind == "shot":
        assert (lag <= 8).all()
    until = lag + 32 if kind == "shot" else np.full(len(lag), 40)
    dead = q["fall"] - q["age_read"] <= until
    source = z["by"][r, j]
    front = dead & (source == who)
    other = dead & (source >= 0) & (source != who)
    shot = y["shot"]
    impact = y["impact"]
    assert not (front & other).any() and (impact <= shot).all()
    a, e = window(z["raw"], r, now, 40)
    _, tick, src, dst, gun, event, hp = e.T
    dealt = (
        (src >= 0) & (src // 5 == j[a] // 5) & (src != j[a]) & (dst == who[a]) & (gun == 1) & (event == 0) & (hp > 0)
    )
    timely = dealt & (tick <= now[a] + until[a]) & (tick < z["fall"][r[a], j[a]])
    support = np.bincount(a[timely], minlength=len(r)) > 0
    helper_on = q["overlap"][a, src.clip(min=0)]
    exact = np.bincount(a[timely & helper_on], minlength=len(r)) > 0
    watch_kill = other & q["watch"][np.arange(len(r)), source.clip(min=0)]
    assist_time = np.full(len(j), 999)
    np.minimum.at(assist_time, a[timely], tick[timely] - now[a[timely]])
    np.testing.assert_array_equal(assist_time <= 40, support)
    q.update(assist_time=assist_time)
    true = dict(
        assist=support,
        returned=exact,
        watch_kill=watch_kill,
        dead=dead,
        by_other=other,
        by_front=front,
        shot=shot,
        impact=impact,
        secure=impact & ~dead,
        trade=y["trade"],
        win=y["win"],
        shared=m["shared"],
        extra=m["extra"],
    )
    m.update(
        all=np.ones(len(r), bool),
        first=np.isin(np.arange(len(j)), first(r, now, np.zeros(len(r)), j >= 0)),
        hit=impact,
        miss=shot & ~impact,
        quiet=q["action0"][:, 3] == 0,
        ct=j >= 5,
        t=j < 5,
    )
    return q, true, x, m


def forecast(x, truth, group, cv):
    labels = np.column_stack(list(truth.values())).astype(float)
    state = truth["extra"].astype(int) + 2 * truth["shared"]
    branch = np.eye(4)
    p = {name: np.full_like(labels, np.nan) for name in [*x, "stage"]}
    for train, test in cv:
        tr, te = train[group], test[group]
        assert not (tr & te).any() and np.isnan(p["peer"][te]).all()
        for key, val in x.items():
            a, b = scale(val, tr, te)
            p[key][te] = expit(b @ logits(a, labels[tr], steps=14))
            if key == "audio":
                observed = branch[state[tr]]
                pred = expit(b @ logits(a, observed, steps=14))
                pred = pred / pred.sum(1, keepdims=True)
                beta = logits(np.c_[a, observed * 8], labels[tr], steps=14)
                possible = expit((b @ beta[:-4])[:, None, :] + 8 * beta[-4:][None, :, :])
                p["stage"][te] = (pred[:, :, None] * possible).sum(1)
    assert all(np.isfinite(a).all() for a in p.values())
    return {k: dict(zip(truth, v.T, strict=True)) for k, v in p.items()}


def descriptive(rows, d, q, y, m, p, kind):
    for scope, flag in m.items():
        rows.append(
            dict(
                kind="group",
                cohort=kind,
                scope=scope,
                n=flag.sum(),
                rounds=len(np.unique(q["r"][flag])),
                **{k: v[flag].sum() for k, v in y.items()},
            )
        )
    masks = {
        "split": (m["extra"], m["front"]),
        "aimed": (m["aimed"], m["front"]),
        "wide": (m["wide"], m["front"] & (m["wide"] | ~m["extra"])),
        "other": (m["extra"], m["all"]),
        "hidden": (m["hidden"], m["hidden"] | ~m["extra"]),
        "shared": (m["shared"], m["same"] & m["mate"]),
        "busy": (m["shared"], m["same"] & m["any_ally"]),
        "aid_under_fire": (m["shared"], m["same"] & m["mate"] & m["extra"]),
        "overlap": (m["proxy"], m["same"] & m["any_ally"]),
        "on_hit": (m["extra"], m["hit"]),
        "on_miss": (m["extra"], m["miss"]),
    }
    for scope, (flag, sel) in masks.items():
        if min((sel & flag).sum(), (sel & ~flag).sum()) < 12:
            continue
        g, levels = pd.factorize(d.series.iloc[q["r"][sel]])
        n = len(levels)
        boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def mean_ci(value, arm, g=g, boot=boot):
            volume = np.bincount(g, arm)
            total = np.bincount(g, value * arm)
            weight = boot @ volume
            return total.sum() / volume.sum(), (boot @ total) / np.where(weight > 0, weight, np.nan)

        for target in ("dead", "by_other", "by_front", "impact", "assist", "win", "secure", "trade"):
            for model in ("raw", "peer"):
                value = y[target][sel].astype(float)
                if model == "peer":
                    value -= p["peer"][target][sel]
                a, b = mean_ci(value, flag[sel])
                c, e = mean_ci(value, ~flag[sel])
                lo, hi = np.nanquantile(b - e, [0.025, 0.975])
                rows.append(
                    dict(
                        kind="contrast",
                        cohort=kind,
                        scope=scope,
                        model=model,
                        target=target,
                        n=flag[sel].sum(),
                        comparison=(~flag[sel]).sum(),
                        series=n,
                        observed=a,
                        base=c,
                        gain=a - c,
                        low=lo,
                        high=hi,
                    )
                )


def assess(rows, d, q, y, m, p, kind, split):
    common = ["dead", "by_other", "by_front", "impact", "assist", "secure", "trade", "win"]
    tests = {
        ("peer", "base"): common + ["shared", "extra"],
        ("proxy", "peer"): common + ["shared", "extra", "returned"],
        ("proxy", "stale"): ["shared", "dead", "assist", "secure"],
        ("proxy", "rotated"): ["shared", "dead", "assist", "secure"],
        ("audio", "proxy"): common + ["extra", "returned"],
        ("audio", "peer"): ["assist", "returned", "dead", "win"],
        ("audio", "step"): ["assist", "dead", "win"],
        ("audio", "gun"): ["assist", "dead", "win"],
        ("audio", "old_audio"): ["dead", "by_other", "extra", "win", "assist"],
        ("stage", "audio"): common,
        ("matched", "audio"): common,
        ("front", "matched"): common,
        ("front", "earlier"): ["dead", "by_front", "win"],
        ("front", "displaced"): ["dead", "by_front", "win"],
        ("front", "screen"): ["dead", "by_front", "win"],
        ("extra", "front"): common,
        ("extra", "past"): common,
        ("extra", "wrong"): common,
        ("extra", "solo"): common,
        ("extra", "no_match"): common,
        ("extra", "audio"): common,
    }
    for scope in ("all", "first", "ct", "t", "quiet", "miss", "hit", "same", "mate"):
        mask = m[scope]
        if scope != "all" and (split != "strict" or (kind == "fixed" and scope in ("miss", "hit"))):
            continue
        ci = bootstrap(d, q["r"][mask])
        for (model, ref), targets in tests.items():
            if scope != "all" and (model, ref) not in (
                ("extra", "front"),
                ("front", "matched"),
                ("proxy", "peer"),
                ("audio", "peer"),
            ):
                continue
            for key in targets:
                if scope != "all" and key not in ("dead", "by_other", "assist"):
                    continue
                obs = y[key][mask]
                pred = p[model][key][mask]
                old = p[ref][key][mask]
                loss = (pred - obs) ** 2
                base = (old - obs) ** 2
                rows.append(
                    dict(
                        kind="score",
                        cohort=kind,
                        split=split,
                        scope=scope,
                        target=key,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        rounds=len(np.unique(q["r"][mask])),
                        pred=pred.mean(),
                        observed=obs.mean(),
                        score=loss.mean(),
                        base=base.mean(),
                        **ci(base - loss),
                    )
                )
    for key in ("dead", "by_other", "assist", "win"):
        print(
            kind,
            split,
            key,
            y[key].sum(),
            {
                name: round(float(((p[name][key] - y[key]) ** 2).mean()), 6)
                for name in ("peer", "proxy", "audio", "stage", "matched", "front", "extra")
            },
            flush=True,
        )


def calls(rows, d, q, y, m, p):
    r, now = q["r"], q["now"]
    for key, cuts in (("dead", (0.2, 0.35)), ("secure", (0.20, 0.35)), ("assist", (0.10, 0.20))):
        for model in ("peer", "proxy", "audio", "stage"):
            prob = p[model][key]
            for cut in cuts:
                chosen = first(r, now, prob, prob >= cut)
                if not len(chosen):
                    continue
                valid = chosen[y[key][chosen]]
                lag = q["fall"] - q["age_read"] if key == "dead" else q["lag"]
                if key == "assist":
                    lag = q["assist_time"]
                lead = np.median(lag[valid]) / 64 if len(valid) else np.nan
                rows.append(
                    dict(
                        kind="call",
                        cohort="fixed",
                        model=model,
                        target=key,
                        cut=cut,
                        n=len(chosen),
                        rounds=len(np.unique(r)),
                        hits=len(valid),
                        miss=len(chosen) - len(valid),
                        lead=lead,
                        pred=prob[chosen].mean(),
                        observed=y[key][chosen].mean(),
                    )
                )
                if model != "audio" or cut != 0.2:
                    continue
                if key == "assist":
                    cases = dict(aid=y["returned"] & m["proxy"], false_aid=~y["assist"] & m["proxy"])
                elif key == "dead":
                    cases = dict(
                        secondary=y["watch_kill"] & y["shot"],
                        survived=~y["dead"] & y["shot"],
                        front=y["by_front"] & y["shot"],
                    )
                else:
                    continue
                for label, flag in cases.items():
                    possible = chosen[flag[chosen]]
                    if not len(possible):
                        continue
                    i = possible[prob[possible].argmax()]
                    game = d.iloc[r[i]]
                    print(
                        "replay",
                        label,
                        game.pair,
                        game["map"],
                        game["round"],
                        now[i],
                        "CT" if q["j"][i] >= 5 else "T",
                        q["j"][i] % 5 + 1,
                        round(float(prob[i]), 3),
                        "ticks to shot",
                        q["lag"][i] if q["lag"][i] <= 40 else ">40",
                        "ticks to",
                        key,
                        lag[i] if lag[i] <= 40 else ">40",
                        {k: int(m[k][i]) for k in ("shared", "proxy", "front", "extra", "wide", "hidden")},
                        {k: int(y[k][i]) for k in ("impact", "assist", "win")},
                        flush=True,
                    )


def main():
    d, z, rows, q, y, x, m = data()
    for name in ("shot", "fixed"):
        a, truth, forms, mask = cohort(z, q, y, x, m, name)
        print(name, len(a["r"]), {key: int(f.sum()) for key, f in mask.items()}, flush=True)
        group, plan = folds(d, a["r"])
        for split, cv in plan.items():
            p = forecast(forms, truth, group, cv)
            assess(rows, d, a, truth, mask, p, name, split)
            if split == "strict":
                descriptive(rows, d, a, truth, mask, p, name)
                if name == "fixed":
                    calls(rows, d, a, truth, mask, p)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
