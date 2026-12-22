"""Pyromorphite. Does ally fire connect before an imminent rival shot?

Development only. Repeat Mimetite at its fixed reading eight ticks
after an anonymous single-rival screen. The focal has not fired for the
preceding half second through onset or in those eight ticks. Include
every living ally as a separate candidate. Fresh means no candidate
discharge in the last 32 ticks through reading. Recent covers all others.
The same ally and firefight can appear under multiple focal contacts.

Outcome is the first opposing player taking gun damage from the candidate
within 40 ticks after reading and strictly before the focal player dies.
Distinguish the original contact (Same), another opponent (Other) and no
damage. Exclude simultaneous mixed victims from conditional scoring.
Damage indicates the actual victim, not intended aim. A missed shot
cannot identify a target. Use public and friendly observations and
anonymous demo estimates of screens, matched bearings and cues as in
Mimetite. No opposing state or exact target identity as predictors.
Fit direct outcomes on all candidates. Stage multiplies forecast damage
by the conditional Same forecast trained only on damaging candidates.
Evaluate the conditional model separately on held damage as a diagnostic.
Same_first requires that first victim on the first discharge. Safe
additionally to Same requires focal survival through 40 ticks.
Follow up on Gun with the candidate and focal gun estimates separately,
time-matched gun report occupancy alone and gun estimates through
onset. Direction means relative alignment to yaw with 30 degree
quantization. First uses the earliest eligible focal in a round.
Unique removes repeated focal clocks for the same candidate and same
damaging discharge, retaining the first reading independent of victim.
Exclude already fallen rivals for the Alive diagnostic. These are
scoring subsets, not inputs to forecasts.

The primary target test adds anonymous matches to History among fresh
candidates who deal damage. Also score all fresh candidates prospectively.

The second study is spectator-only and uses two overlapping clocks.
Fire aligns to the first discharge, including misses. Harm aligns to
the first damage to any opponent. At both clocks keep the original rival
alive just before that event. Read the last pose strictly earlier than
the action and within eight ticks. Screen uses map, smoke, camera and
flash estimates. Threat means a discharge by the original rival in
the last eight ticks strictly before action, or the focal on that
rival's estimated screen within ten horizontal degrees. Treat a same-tick
rival shot separately since ordering is unresolved. Preceding means no prior damage to the rival from another
friendly during the eight ticks strictly before action. No upcoming shot is
observed directly. It is not possible to infer an interruption or a
causal effect from a missing shot. Do not use this analysis in advice.

Separate rival fire within 8 or 16 ticks strictly after the action,
rival gun damage to focal or ally within 16, focal death within 32,
and round win. Classify no return through +8 into immediate lethal
candidate hits, competing death or round end and quiet while still
active. Check fresh hits among threatened cases without tied shots.
Compare with other outcomes at that clock. For adjustment fit a
reference forecast in training cases not hitting the original rival
on that tick. Features include strictly pre-event opposing gaze,
health, movement, scope and gunfire and action delay. Compare raw rates
and held residuals. These are observational contrasts. Selected shot
clocks, overlapping episodes, small samples and unobserved weapons or
intent limit interpretation.

Strict excludes both teams, tournament and map. Teams allows map.
Maps excludes only map. Positive Brier gain means lower error, paired
whole-series resampling with fixed forecasts, 5000 draws. Alert one
candidate per round at earliest qualifying reading then highest score.
Lead is seconds to damage on hits. Replay ticks are absolute. Team
slots are one-based. Exploratory comparisons only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from adamiteview16 import TriangleMesh, bearing, body, camera, clear, clouds, eye, norm, obscured, rtcore_scene, wrap
from mimetiteview16 import OUT, assemble, bootstrap, first, folds, load, logits, read, scale, window
from scipy.special import expit

FILE = OUT / "pyromorphiteview.csv"


def target(z, q, m, y):
    r, f, now, who = (q[k] for k in ("r", "j", "now", "who"))
    u, j = m["u"], m["j"]
    matrix = np.full((len(r), 10), -1)
    matrix[u, j] = np.arange(len(u))
    a, e = window(z["raw"], r, now, 40)
    _, tick, src, dst, gun, kind, hp = e.T
    k = matrix[a, src.clip(min=0)]
    dealt = (
        (k >= 0)
        & (src >= 0)
        & (dst >= 0)
        & (src // 5 != dst // 5)
        & (gun == 1)
        & (kind == 0)
        & (hp > 0)
        & (tick < z["fall"][r[a], f[a]])
    )

    def time(mask):
        out = np.full(len(u), 999)
        np.minimum.at(out, k[mask], tick[mask] - now[a[mask]])
        return out

    original = time(dealt & (dst == who[a]))
    different = time(dealt & (dst != who[a]))
    np.testing.assert_array_equal(m["hit"], original)
    lag = np.minimum(original, different)
    harm = lag <= 40
    np.testing.assert_array_equal(harm, y["any_damage"])
    mixed = harm & (original == different)
    same = original < different
    other = different < original
    np.testing.assert_array_equal(harm, same | other | mixed)
    assert (lag >= m["shot"]).all()
    m.update(lag=lag, alive=q["rival"][u] > 8)
    return dict(
        harm=harm,
        same=same,
        other=other,
        mixed=mixed,
        same_first=same & (lag == m["shot"]),
        safe=same & (q["focal_alive"][u] > 40),
        win=q["won"][u],
    )


def screen(d, z, r, tick, x, who, focus, actor):
    """Use rival to focal and rival to assisting ally rays only."""
    frame = d.iloc[r].reset_index(drop=True)
    frame["seconds"] = (tick - z["start"][r]) / 64
    smoke = clouds(frame)
    raw = np.zeros((len(r), 10, 10), bool)
    for name, sub in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        a = np.tile(sub, 2)
        j = np.r_[focus[sub], actor[sub]]
        start = eye(x[a, who[a]])
        stop = body(x[a, j])
        raw[a, who[a], j] = (clear(scene, start, stop) | clear(scene, start, eye(x[a, j]))) & ~obscured(
            smoke, a, start, stop
        )
        del mesh, scene, tri
    return camera(x, raw)[np.arange(len(r)), who]


def align(rows, d, z, b, q, m, truth):
    u = m["u"]
    index = []
    for name, lag in [("fire", m["shot"]), ("harm", m["lag"])]:
        who = q["who"][u]
        r = q["r"][u]
        t = q["now"][u] + lag
        in_time = lag <= 40
        alive = z["fall"][r, who] >= t
        active = z["end"][r] >= t
        age = m["age"] + lag
        position = b["off"].searchsorted(age) - 1
        diff = age - b["off"][position]
        ok = in_time & alive & active & (diff <= 8)
        assert (diff > 0).all()
        rows.append(
            dict(
                kind="alignment",
                scope=name,
                n=in_time.sum(),
                retained=ok.sum(),
                lost_rival=(in_time & ~alive).sum(),
                late_pose=(in_time & alive & (diff > 8)).sum(),
                ended=(in_time & alive & ~active).sum(),
            )
        )
        index.append(np.flatnonzero(ok))
    h = np.concatenate(index)
    fire = np.arange(len(h)) < len(index[0])
    lag = np.where(fire, m["shot"][h], m["lag"][h])
    u = u[h]
    r, f, who, now = (q[key][u] for key in ("r", "j", "who", "now"))
    j = m["j"][h]
    at = now + lag
    age = m["age"][h] + lag
    ix = b["off"].searchsorted(age) - 1
    gap = age - b["off"][ix]
    x = b["x"][q["u"][u], ix]
    prior = b["x"][q["u"][u], ix - 1]
    w = np.arange(len(h))
    rival = x[w, who]
    assert (rival[:, 5] > 0).all()
    assert ((gap >= 1) & (gap <= 8)).all()
    shown = screen(d, z, r, at - gap, x, who, f, j)

    def angle(dst):
        diff = body(x[w, dst]) - eye(rival)
        angle = abs(wrap(bearing(diff) - rival[:, 3]))
        seen = shown[w, dst]
        aimed = seen & (angle <= 10)
        return aimed, np.c_[seen, aimed, np.exp(-angle / 5) * seen, norm(diff).clip(max=1800)]

    front, front_x = angle(f)
    side, side_x = angle(j)
    a, e = window(z["raw"], r, at - 33, 65)
    _, tick, src, dst, gun, kind, hp = e.T
    dt = tick - at[a]
    rival_gun = (src == who[a]) & (gun == 1)
    enemy_shot = rival_gun & (kind == 2)
    enemy_hit = rival_gun & (kind == 0) & (hp > 0)
    immediate = (src == j[a]) & (dst == who[a]) & (gun == 1) & (dt == 0)

    def count(mask):
        return np.bincount(a[mask], minlength=len(h))

    def happened(mask):
        return count(mask) > 0

    def delay(mask):
        first = np.full(len(h), 999)
        np.minimum.at(first, a[mask], dt[mask])
        return first

    hit = happened(immediate & (kind == 0) & (hp > 0))
    kill = happened(immediate & (kind == 1))
    opening = (m["shot"][h] == m["hit"][h]) & fire
    np.testing.assert_array_equal(hit[fire], opening[fire])
    np.testing.assert_array_equal(hit[~fire], (truth["same"] | truth["mixed"])[h[~fire]])
    assert (kill <= hit).all()
    recent = enemy_shot & (dt < 0)
    since = np.full(len(h), 999)
    np.minimum.at(since, a[recent], -dt[recent])
    burst = since <= 8
    tie = happened(enemy_shot & (dt == 0))
    shot = delay(enemy_shot & (dt > 0))
    fire8 = shot <= 8
    fire16 = shot <= 16
    after = (dt > 0) & (dt <= 16)
    hurt = happened(enemy_hit & after & (dst == f[a]))
    turn = happened(enemy_hit & after & (dst == j[a]))
    stop = (z["fall"][r, who] <= at + 8) | (z["end"][r] <= at + 8)
    dead = z["fall"][r, f] <= at + 32
    present = ~fire8 & ~stop
    blocked = ~fire8 & stop & ~kill
    assert not (kill & fire8).any()
    np.testing.assert_array_equal(~fire8, kill | blocked | present)
    t = dict(
        fire8=fire8,
        fire16=fire16,
        hurt=hurt,
        hurt_ally=turn,
        dead=dead,
        win=q["won"][u],
        lethal=kill,
        stopped=blocked,
        quiet=present,
    )
    threat = front | burst
    prior_hit = happened(
        (dt < 0)
        & (dt >= -8)
        & (src >= 0)
        & (src // 5 == f[a] // 5)
        & (src != j[a])
        & (dst == who[a])
        & (kind == 0)
        & (gun == 1)
        & (hp > 0)
    )
    context = np.c_[
        rival[:, 5:12],
        rival[:, 14] > 0,
        front_x,
        side_x,
        norm(rival[:, :2] - prior[w, who, :2]),
        abs(wrap(rival[:, 3] - prior[w, who, 3])),
        burst,
        since.clip(max=32),
        np.exp(-since / 8),
        count(recent),
        count(enemy_hit & (dt < 0)),
        x[w, f, 5],
        x[w, j, 5],
        m["fresh"][h],
        m["matched"][h],
        lag,
        gap,
        j // 5,
    ]
    assert np.isfinite(context).all()
    return (
        dict(
            r=r,
            h=h,
            u=u,
            at=at,
            shot=shot,
            f=f,
            j=j,
            fire=fire,
            hit=hit,
            threat=threat,
            tie=tie,
            front=front,
            burst=burst,
            side=side,
            fresh=m["fresh"][h],
            lag=lag,
            clear=~prior_hit,
            first=m["first"][h],
            fresh64=m["back"][h] >= 64,
            precise=gap <= 4,
        ),
        context,
        t,
    )


def refit(q, m, y, x, group, cv, strict):
    n = len(m["u"])
    u = m["u"]
    # The terminal three columns in Match are candidate contact alignment.
    compact = np.c_[m["fresh"], m["on"], m["earlier"], m["injured"], m["back"].clip(max=64)]
    variants = {k: x[k] for k in ("history", "match", "gun", "audio", "stale", "rotated", "wrong")}
    gun = x["gun"][:, -8:]
    previous = x["old"][:, -16:][:, 1::2]
    variants.update(
        actor=np.c_[x["match"], gun[:, :4]],
        focal=np.c_[x["match"], gun[:, 4:]],
        old_gun=np.c_[x["match"], previous],
        occupancy=np.c_[x["match"], gun[:, [0, 1, 4, 5]]],
    )
    variants.update(compact=compact, pair=np.c_[compact, x["match"][:, -3:]])
    if not strict:
        variants = {key: val for key, val in variants.items() if key not in ("stale", "rotated", "wrong")}
    target = np.column_stack(list(y.values())).astype(float)
    joint = {k: np.full_like(target, np.nan) for k in variants}
    choose = {k: np.full(n, np.nan) for k in variants}
    for train, test in cv:
        tr, te = train[group][u], test[group][u]
        unique = tr & y["harm"] & ~y["mixed"]
        assert not (tr & te).any() and np.isnan(choose["match"][te]).all()
        for key, features in variants.items():
            a, b = scale(features, tr, te)
            joint[key][te] = expit(b @ logits(a, target[tr], steps=14))
            a, b = scale(features, unique, te)
            choose[key][te] = expit(b @ logits(a, y["same"][unique, None].astype(float), steps=14))[:, 0]
    assert all(np.isfinite(a).all() for a in [*joint.values(), *choose.values()])
    out = {key: dict(zip(y, value.T, strict=True)) for key, value in joint.items()}
    # In the rare mixed case this predicts a split among resolvable victims.
    for key in ("match", "audio", "gun"):
        out[key + "_stage"] = dict(same=out[key]["harm"] * choose[key])
    return out, choose


def compare(rows, d, r, scope, mask, name, y, p, tests, split, kind):
    ci = bootstrap(d, r[mask])
    for model, ref in tests:
        if model not in p or ref not in p:
            continue
        actual = y[mask]
        value = p[model][mask]
        old = p[ref][mask]
        loss = (value - actual) ** 2
        base = (old - actual) ** 2
        rows.append(
            dict(
                kind=kind,
                scope=scope,
                split=split,
                model=model,
                ref=ref,
                target=name,
                n=mask.sum(),
                rounds=len(np.unique(r[mask])),
                pred=value.mean(),
                observed=actual.mean(),
                score=loss.mean(),
                base=base.mean(),
                **ci(base - loss),
            )
        )


def score(rows, d, q, m, y, joint, choose, split):
    r = q["r"][m["u"]]
    fresh = m["fresh"]
    masks = dict(
        all=r >= 0,
        fresh=fresh,
        recent=~fresh,
        fresh16=m["back"] >= 16,
        fresh64=m["back"] >= 64,
        first=fresh & m["first"],
        multi=fresh & m["multi"],
        visible=fresh & m["on"],
        aligned=fresh & m["matched"],
        open=fresh & ~m["injured"],
    )
    order = np.lexsort((q["now"][m["u"]], q["now"][m["u"]] + m["lag"], m["j"], r))
    stamp = (r * 10 + m["j"]) * 10**7 + q["now"][m["u"]] + m["lag"]
    unique = np.zeros(len(stamp), bool)
    unique[order[np.unique(stamp[order], return_index=True)[1]]] = True
    masks.update(unique=fresh & unique, alive=fresh & m["alive"])
    controls = [
        ("match", "history"),
        ("match", "rotated"),
        ("match", "stale"),
        ("match", "wrong"),
        ("gun", "match"),
        ("gun", "history"),
        ("gun", "actor"),
        ("gun", "focal"),
        ("gun", "old_gun"),
        ("gun", "occupancy"),
        ("audio", "match"),
        ("pair", "compact"),
        ("pair", "match"),
    ]
    for scope, mask in masks.items():
        main = scope in ("all", "fresh", "recent")
        if not main and split != "strict":
            continue
        test = controls if main else [("match", "history"), ("gun", "history"), ("gun", "match"), ("pair", "compact")]
        known = mask & y["harm"] & ~y["mixed"]
        if known.sum() >= 20:
            compare(rows, d, r, scope, known, "same", y["same"], choose, test, split, "conditional")
        for name in ("same", "harm", "other", "same_first", "safe"):
            if scope == "unique":
                continue
            if name != "same" and (not main or split != "strict"):
                continue
            extra = (
                [("match_stage", "match"), ("audio_stage", "audio"), ("gun_stage", "gun"), ("gun_stage", "history")]
                if name == "same"
                else []
            )
            pred = {key: value[name] for key, value in joint.items() if name in value}
            compare(rows, d, r, scope, mask, name, y[name], pred, test + extra, split, "joint")
        if main:
            print(
                split,
                scope,
                known.sum(),
                int(y["same"][known].sum()),
                {k: round(float(((v[known] - y["same"][known]) ** 2).mean()), 5) for k, v in choose.items()},
                flush=True,
            )


def alarms(rows, d, q, m, y, joint):
    u = m["u"]
    r = q["r"][u]
    for scope, mask in (("fresh", m["fresh"]), ("recent", ~m["fresh"])):
        for key in ("history", "match", "gun", "match_stage", "audio_stage", "gun_stage"):
            p = joint[key]["same"]
            for cut in (0.1, 0.2, 0.35):
                ids = first(r, q["now"][u], p, mask & (p >= cut))
                if not len(ids):
                    continue
                hit = ids[y["same"][ids]]
                rows.append(
                    dict(
                        kind="call",
                        scope=scope,
                        model=key,
                        cut=cut,
                        n=len(ids),
                        rounds=len(np.unique(r[mask])),
                        hits=len(hit),
                        miss=len(ids) - len(hit),
                        pred=p[ids].mean(),
                        observed=len(hit) / len(ids),
                        other=y["other"][ids].sum(),
                        no_harm=(~y["harm"])[ids].sum(),
                        mixed=y["mixed"][ids].sum(),
                        lead=np.median(m["lag"][hit]) / 64 if len(hit) else np.nan,
                    )
                )
    for name, status in (("fresh", m["fresh"]), ("recent", ~m["fresh"])):
        for label, scope in (
            ("all", status),
            ("paired", status & m["matched"]),
            ("different", status & ~m["matched"] & m["on"]),
            ("absent", status & ~m["on"]),
        ):
            rows.append(
                dict(kind="target", scope=name, model=label, n=scope.sum(), **{k: z[scope].sum() for k, z in y.items()})
            )


def reference(d, r, x, t, include, split):
    group, plan = folds(d, r)
    labels = np.column_stack([t[k] for k in ("fire8", "fire16", "hurt", "hurt_ally", "dead", "win")]).astype(float)
    pred = np.full_like(labels, np.nan)
    for train, test in plan[split]:
        tr, te = train[group] & include, test[group]
        assert (not (tr & te).any()) and tr.any()
        a, b = scale(x, tr, te)
        pred[te] = expit(b @ logits(a, labels[tr], steps=16))
    assert np.isfinite(pred).all()
    return dict(zip(("fire8", "fire16", "hurt", "hurt_ally", "dead", "win"), pred.T, strict=True))


def contrast(rows, d, r, flag, mask, t, expect, clock, scope, split):
    left = mask & flag
    right = mask & ~flag
    if min(left.sum(), right.sum()) < 10:
        return
    g, levels = pd.factorize(d.series.iloc[r[mask]])
    n = len(levels)
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

    def rate(data, group):
        scores = np.bincount(g, data * group)
        counts = np.bincount(g, group)
        full = boot @ counts
        return scores.sum() / counts.sum(), (boot @ scores) / np.where(full > 0, full, np.nan)

    for target, pred in expect.items():
        if split != "strict" and target != "fire8":
            continue
        for model in ("raw", "residual"):
            if split != "strict" and model == "raw":
                continue
            value = t[target][mask].astype(float)
            if model == "residual":
                value -= pred[mask]
            a, b = rate(value, flag[mask])
            c, e = rate(value, ~flag[mask])
            lo, hi = np.nanquantile(b - e, [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast",
                    clock=clock,
                    scope=scope,
                    model=model,
                    target=target,
                    split=split,
                    n=left.sum(),
                    comparison=right.sum(),
                    series=n,
                    observed=a,
                    base=c,
                    gain=a - c,
                    low=lo,
                    high=hi,
                )
            )


def diagnosis(rows, d, q, k, features, outcomes):
    for clock, selected in (("fire", k["fire"]), ("harm", ~k["fire"])):
        data = {key: val[selected] for key, val in k.items()}
        t = {key: val[selected] for key, val in outcomes.items()}
        hit, fresh, threat, tie, r = [data[key] for key in ("hit", "fresh", "threat", "tie", "r")]
        focus = threat & ~tie
        fresh_threat = fresh & focus
        recent_threat = ~fresh & focus
        panels = dict(
            all=r >= 0,
            threat=focus,
            fresh=fresh_threat,
            recent=recent_threat,
            nonfatal=fresh_threat & ~t["lethal"],
            continued=focus & ~t["lethal"],
            fresh_front=fresh_threat & data["front"],
            fresh_burst=fresh_threat & data["burst"],
            front=data["front"] & ~tie,
            burst=data["burst"] & ~tie,
            ties=threat & tie,
            preceding=fresh_threat & data["clear"],
            fresh64=focus & data["fresh64"],
            precise=fresh_threat & data["precise"],
            first=fresh_threat & data["first"],
        )
        for split in ("strict", "teams", "maps"):
            pred = reference(d, r, features[selected], t, ~hit & ~tie, split)
            for scope, mask in panels.items():
                if split != "strict" and scope not in ("fresh", "nonfatal", "threat"):
                    continue
                contrast(rows, d, r, hit, mask, t, pred, clock, scope, split)
                if split != "strict":
                    continue
                for name, group in (("same", hit), ("control", ~hit)):
                    use = mask & group
                    if not use.any():
                        continue
                    rows.append(
                        dict(
                            kind="risk",
                            clock=clock,
                            scope=scope,
                            model=name,
                            n=use.sum(),
                            rounds=len(np.unique(r[use])),
                            ties=tie[use].sum(),
                            expected=pred["fire8"][use].mean(),
                            **{k: v[use].sum() for k, v in t.items()},
                        )
                    )
            if split != "strict":
                continue
            for label, group in dict(kill=t["lethal"], reply=t["hurt"], quiet=t["quiet"]).items():
                ids = np.flatnonzero(fresh_threat & hit & group)
                if not len(ids):
                    continue
                h = ids[pred["fire8"][ids].argmax()]
                game = d.iloc[r[h]]
                print(
                    "example",
                    clock,
                    label,
                    game.pair,
                    game["map"],
                    game["round"],
                    q["now"][data["u"][h]],
                    "event",
                    data["at"][h],
                    "CT" if data["f"][h] >= 5 else "T",
                    "focal",
                    data["f"][h] % 5 + 1,
                    "ally",
                    data["j"][h] % 5 + 1,
                    "risk",
                    round(float(pred["fire8"][h]), 3),
                    "shot",
                    data["shot"][h],
                    {key: int(t[key][h]) for key in ("lethal", "hurt", "dead", "win")},
                    flush=True,
                )


def main():
    d, rows, q, m, y, x, _ = assemble()
    meta, z = load()
    np.testing.assert_array_equal(meta.series, d.series)
    truth = target(z, q, m, y)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        joint, choose = refit(q, m, truth, x, group, cv, split == "strict")
        score(rows, d, q, m, truth, joint, choose, split)
        if split == "strict":
            alarms(rows, d, q, m, truth, joint)
    k, features, outcomes = align(rows, d, z, read(), q, m, truth)
    diagnosis(rows, d, q, k, features, outcomes)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
