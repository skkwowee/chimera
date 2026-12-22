"""Andradite. Could a moving pair meet before either re-aims?

Spectator only. Hiddenite's quiet listener after an ally death. At 32
ticks predict which of the two participants deals the first gun damage
and whether that hit kills. The listener's first opponent in 96 ticks
must be the killer. Earlier fights with others, no involvement, ties,
and early ends without the event count as none. Same training-only
empirical damage tails, same clocks and same held refits as Hiddenite.
No realized exposure, encounter participant or future positions as inputs.

Primary: summed three-class Brier for listener fatal, killer fatal, or
neither across all eligible pauses. Forward versus static. Secondary
ordered contact, trade and survival. Forecast pairs use static
head and chest rays from projections at 0.25 and 0.625 seconds using
both current 0.25s displacements; allow either actor to stop. Clip
through-wall eye travel by first intersection. Hold aim, height, flash and
smoke fixed. This does not guarantee navigability. Reverse, stale and
wrong surviving ally motion controls retain actual orientation and state.
Separate exploratory depletion features reflect clip changes and recent
shots, not definite ability to fire. Weapon class and helmet refer to
the initial kill. No player-facing knowledge inferred.

Strict excludes teams, event and map. Positive gains lower Brier except
calibration reports observed minus predicted. Bootstrap series with
fitted predictions fixed. Overlapping clocks, first threshold crossing
per round in alerts, ties by score then row. Long means at least one
second until first HP. Clean adds at least one second to next gunshot
by either participant. Half uses 0.5s for both. Early outcomes remain
failures. Ordered labels use direction of the first unambiguous HP.
Death and trade labels additionally require that same initial exchange.
Conditional direction is fit only on training encounters. Fixed holds
the forward model's pair probability constant and varies only predicted
first-hit direction. Opening means a projected unobstructed head ray
at either horizon when none now. Static retains current relative speed,
weapon changes and eye rays. Moving omits the extra fire history. Development only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from camelliaview16 import first
from dahliaview16 import load, norm
from hiddeniteview16 import forecast, inputs, setup
from history16 import OUT
from prehniteview16 import data
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from varisciteview16 import ridge
from zirconoliteview16 import align


def motion(t, z):
    event, _ = load()
    idx = {(r, tick): j for j, (r, tick) in enumerate(zip(event["r"], event["tick"], strict=True))}
    e = np.array([idx[(r, k - 32)] for r, k in zip(t["r"], t["tick"], strict=True)])
    x = tracks(event)
    arms = np.c_[t["i"], z["killer"]]
    poses = x[e[:, None, None], np.array([3, 5, 7])[None, :, None], arms[:, None, :]]
    now = poses[:, 2]
    pair = now[:, :, :3] - poses[:, 1, :, :3]
    last = poses[:, 1, :, :3] - poses[:, 0, :, :3]
    live = t["live"]
    slots = np.arange(10)
    allies = (slots // 5 == arms[:, :, None] // 5) & live[:, None, :] & (slots != arms[:, :, None])
    nextslot = np.where(allies, (slots - arms[:, :, None]) % 5, 99).argmin(2)
    partner = np.where(allies.any(2), nextslot, arms)
    substitute = x[e[:, None], 7, partner, :3] - x[e[:, None], 5, partner, :3]
    np.testing.assert_allclose(now[:, 0], t["own"][:, -1])
    moves = {}
    for key, value in dict(forward=pair, reverse=-pair, stale=last, substitute=substitute).items():
        v = value.copy()
        v[:, :, 2] = 0
        v *= np.minimum(1, 65 / norm(v).clip(min=1))[:, :, None]
        moves[key] = v
    return poses, moves


def advance(scene, start, step):
    # Clip each straight segment just before its first static obstruction.
    delta = np.ascontiguousarray(step.reshape(-1, 3), dtype="f")
    origin = np.ascontiguousarray(start.reshape(-1, 3), dtype="f")
    fraction = scene.run(origin, delta, query="DISTANCE").clip(0, 1)
    move = (fraction - 0.04).clip(0, 1)
    return start + step * move.reshape(start.shape[:2] + (1,))


def probe(scene, bank, ix, players, p, q):
    line = clear(scene, p, q) & ~obscured(bank, ix, p, q)
    v = q - p
    gap = np.exp(-norm(v) / 700)
    values = [line, line * gap]
    for a, b, role in ((p, q, 0), (q, p, 1)):
        chest = b.copy()
        chest[:, 2] -= 18
        direct = line | (clear(scene, a, chest) & ~obscured(bank, ix, a, chest))
        aim = align(players[:, role], (b - a)[:, None, :])[:, 0]
        values.extend([direct, direct * aim, direct * aim * gap])
    return np.column_stack(values)


def projection(d, t, poses, moves):
    n = len(poses)
    frame = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["seconds"])
    smoke = clouds(frame)
    players = poses[:, 2]
    eye = players[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * players[:, :, 11]
    result = {key: np.zeros((n, 2, 3, 8), "f") for key in moves}
    here = np.zeros((n, 8), "f")
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        orig = eye[ix]
        cur = players[ix]
        here[ix] = probe(scene, smoke, ix, cur, orig[:, 0], orig[:, 1])
        for key, v in moves.items():
            for j, horizon in enumerate([1, 2.5]):
                dest = advance(scene, orig, horizon * v[ix])
                for k, (a, b) in enumerate(((dest, dest), (dest, orig), (orig, dest))):
                    result[key][ix, j, k] = probe(scene, smoke, ix, cur, a[:, 0], b[:, 1])
        del mesh, scene, tri
    t["present"] = here[:, 0] > 0
    t["opens"] = result["forward"][:, :, 0, 0].any(1)
    t["potential"] = result["forward"][:, :, :, 0].mean((1, 2))
    return here, result


def availability(t, poses):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2)]
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    signals = np.zeros((len(lo), 2, 4))
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        fire = raw[a:b]
        dt = t["tick"][j] - fire[:, 1]
        for k, s in enumerate([t["i"][j], t["killer"][j]]):
            times = dt[(fire[:, 2] == s) & (dt >= 0) & (dt < 64)]
            signals[j, k] = [times.min(initial=64) / 64, (times < 8).sum(), (times < 16).sum(), len(times) / 6]
    clip = poses[:, :, :, 8]
    data = []
    for arm in [0, 1]:
        active = clip[:, 2, arm]
        data.extend(
            [
                signals[:, arm],
                (clip[:, 1, arm] - active).clip(-5, 5) / 5,
                (active <= 0),
                active <= 3,
                active > clip[:, 0, arm],
                poses[:, 2, arm, 9],
            ]
        )
    return np.column_stack(data)


def build(d, t, z, base, feats):
    poses, moves = motion(t, z)
    here, projected = projection(d, t, poses, moves)
    discharge = availability(t, poses)
    m = moves["forward"]
    v = poses[:, 2, 1, :3] - poses[:, 2, 0, :3]
    unit = v / norm(v)[:, None].clip(min=1)
    radial = (m * unit[:, None]).sum(2) / 65
    lateral = (m[:, :, 0] * unit[:, 1, None] - m[:, :, 1] * unit[:, 0, None]) / 65
    speed = norm(m) / 65
    common = np.c_[base, *feats]
    state = np.c_[common, here, radial, lateral, abs(lateral), speed]
    static = np.c_[state, discharge]
    x = dict(state=state, static=static)
    for name, q in projected.items():
        # Mixture of joint continuation and independent stops.
        feat = np.c_[q[:, :, 0].reshape(len(q), -1), q[:, :, 1:].mean(1).reshape(len(q), -1)]
        x[name] = np.c_[static, feat]
        if name == "forward":
            x["moving"] = np.c_[state, feat]
            x["solo"] = np.c_[static, q[:, :, 1:].mean(1).reshape(len(q), -1)]
            x["blind"] = np.c_[static, q[:, :, 0, :2].reshape(len(q), -1)]
            x["near"] = np.c_[static, q[:, 0].reshape(len(q), -1)]
            x["far"] = np.c_[static, q[:, 1].reshape(len(q), -1)]
    return x


def estimate(d, t, y, z, base, feats):
    x = build(d, t, z, base, feats)
    labels, mass, prior = forecast(d, t, y, z, base, feats)
    folds, b, _, _ = setup(d, t)
    out = {key: {"hiddenite": prior[key][0]} for key in prior}
    r = t["r"]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2)]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    y["otherfire"] = np.array(
        [
            (raw[a:b, 1] - t["tick"][j])[(raw[a:b, 2] == t["killer"][j]) & (raw[a:b, 1] > t["tick"][j])].min(
                initial=999
            )
            for j, (a, b) in enumerate(zip(lo, hi, strict=True))
        ]
    )
    y["clean"] = (y["lag"] >= 64) & (y["fire"] >= 64) & (y["otherfire"] >= 64)
    y["half"] = (y["lag"] >= 32) & (y["fire"] >= 32) & (y["otherfire"] >= 32)
    observed = np.c_[mass, mass * (y["lag"] >= 64)[:, None], mass * y["clean"][:, None], mass * y["half"][:, None]]
    for key, feat in x.items():
        if key in ("static", "forward", "stale", "reverse", "substitute", "moving"):
            role = ridge(feat, mass[:, :1], y["link"], b, folds, 60, True)
            for split, choice in role.items():
                out[split][key + "_role"] = np.c_[choice, 1 - choice].clip(0, 1)
        scores = ridge(feat, observed, r >= 0, b, folds, 90, True)
        for split, p in scores.items():
            p = p.clip(0, 1)
            for label, score in zip(["", "_long", "_clean", "_half"], np.split(p, 4, axis=1), strict=True):
                out[split][key + label] = score / score.sum(1, keepdims=True).clip(min=1)
    return labels, mass, out, prior


def losses(delta):
    return (delta**2).sum(1) + delta.sum(1) ** 2


def evaluate(d, t, y, mass, out, prior, rows):
    r = t["r"]
    for split, models in out.items():
        cond = prior[split][1]["joint"]
        for scope, use in dict(
            all=r >= 0,
            occluded=~t["present"],
            opening=~t["present"] & t["opens"],
            quiet=~t["interim"] & ~t["team_screen"],
        ).items():
            if split != "strict" and scope != "all":
                continue
            ci = bootstrap(d, r[use])
            for label, flag in [("long", y["lag"] >= 64), ("clean", y["clean"]), ("half", y["half"])]:
                truth = mass * flag[:, None]
                a = losses((models["forward_" + label] - truth)[use])
                for ref in ("static", "reverse", "substitute"):
                    b = losses((models[ref + "_" + label] - truth)[use])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            target=label,
                            ref=ref,
                            n=use.sum(),
                            events=truth[use].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )
            for j, target in enumerate(["fatal", "goal", "death", "trade", "contact"]):
                if scope != "all" and target not in ("fatal", "contact"):
                    continue
                truth = mass if target == "contact" else mass * y[target][:, None]
                scores = {k: p if target == "contact" else p * cond[:, :, j] for k, p in models.items()}
                err = {k: losses((p - truth)[use]) for k, p in scores.items()}
                for ref in [
                    "static",
                    "hiddenite",
                    "reverse",
                    "stale",
                    "substitute",
                    "moving",
                    "solo",
                    "blind",
                    "near",
                    "far",
                    "state",
                ]:
                    if scope != "all" and ref not in ("static", "hiddenite"):
                        continue
                    a, b = err["forward"], err[ref]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            target=target,
                            ref=ref,
                            n=use.sum(),
                            events=truth[use].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def alerts(d, t, y, mass, out, prior, rows):
    r = t["r"]
    ix = np.arange(len(r))
    cond = prior["strict"][1]["joint"][:, :, 0]
    for target in ["fatal", "contact", "long", "clean", "half"]:
        delayed = target in ("clean", "long", "half")
        source = out["strict"]
        truth = mass * (
            y[target][:, None]
            if target in ("clean", "half")
            else ((y["lag"] >= 64)[:, None] if target == "long" else 1)
        )
        if target == "fatal":
            truth = truth * y["fatal"][:, None]
        for name in ["forward", "static", "hiddenite"]:
            key = name + ("_" + target if delayed and name != "hiddenite" else "")
            if delayed and name == "hiddenite":
                continue
            p = source[key]
            if target == "fatal":
                p = p * cond
            direction = p.argmax(1)
            score = p.max(1)
            correct = truth[ix, direction] > 0
            for cut in (
                [0.05, 0.1, 0.15]
                if target == "fatal"
                else [0.1, 0.2, 0.3]
                if target == "contact"
                else [0.03, 0.05, 0.1]
            ):
                a = first(r, t["tick"], score, score >= cut)
                if len(a) < 10:
                    continue
                hit = a[correct[a]]
                rows.append(
                    dict(
                        split="calls",
                        target=target,
                        scope=name,
                        cut=cut,
                        n=len(a),
                        events=len(hit),
                        rounds=len(np.unique(r)),
                        pred=score[a].mean(),
                        rate=correct[a].mean(),
                        late=(y["lag"][hit] >= 64).sum(),
                        clean=y["clean"][hit].sum(),
                        wrong=((truth[a].sum(1) > 0) & ~correct[a]).sum(),
                        trade=y["goal"][hit].sum(),
                        median=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                        **bootstrap(d, r[a])(correct[a] - score[a]),
                    )
                )
                if name == "forward" and cut == 0.1 and target in ("fatal", "contact"):
                    base = source["static"]
                    if target == "fatal":
                        base = base * cond
                    change = score - base[ix, direction]
                    for test in [correct & y["clean"], correct, ~correct]:
                        subset = a[test[a]]
                        if not len(subset):
                            continue
                        i = subset[change[subset].argmax()]
                        g = d.iloc[r[i]]
                        print(
                            target,
                            g.pair,
                            g["map"],
                            g["round"],
                            t["tick"][i],
                            t["i"][i] + 1,
                            t["killer"][i] + 1,
                            "prob",
                            score[i],
                            "base",
                            base[i, direction[i]],
                            "clear",
                            t["present"][i],
                            "open",
                            t["opens"][i],
                            "potential",
                            t["potential"][i],
                            "forecast role",
                            direction[i],
                            "lag",
                            y["lag"][i],
                            "shot",
                            y["fire"][i],
                            "other fire",
                            y["otherfire"][i],
                            "correct",
                            correct[i],
                            "trade",
                            y["goal"][i],
                            flush=True,
                        )


def main():
    d, t, y, f, z = data()
    base, feats = inputs(t, y, f, z)
    _, mass, out, prior = estimate(d, t, y, z, base, feats)
    rows = []
    evaluate(d, t, y, mass, out, prior, rows)
    alerts(d, t, y, mass, out, prior, rows)
    orders(d, t, y, mass, out, rows)
    pd.DataFrame(rows).to_csv(OUT / "andraditeview.csv", index=False, float_format="%.8f")


def orders(d, t, y, mass, out, rows):
    r = t["r"]
    for split, forms in out.items():
        link = y["link"]
        for scope, use in dict(conditional=link, fixed=r >= 0, any_contact=r >= 0).items():
            ci = bootstrap(d, r[use])
            err = {}
            for name in ("forward", "static", "stale", "reverse", "substitute", "moving"):
                role = forms[name + "_role"]
                if scope == "fixed":
                    err[name] = losses((forms["forward"].sum(1, keepdims=True) * role - mass)[use])
                elif scope == "conditional":
                    err[name] = (role[use, 0] - mass[use, 0]) ** 2
                else:
                    err[name] = (forms[name].sum(1)[use] - link[use]) ** 2
            for ref in err:
                if ref == "forward":
                    continue
                a, b = err["forward"], err[ref]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        target="role",
                        ref=ref,
                        n=use.sum(),
                        events=mass[use].sum(),
                        brier=a.mean(),
                        base=b.mean(),
                        **ci(b - a),
                    )
                )


if __name__ == "__main__":
    main()
