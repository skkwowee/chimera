"""Anatase: did a real gun/step message matter, or just an enemy bearing?

Observer-only decomposition on every Tanzanite pair. Same clock, quiet
eligibility and outcomes, source bearings estimated in the previous 32
ticks with fixed radius and friendly veto. Use only past and current
poses, never require any subsequent action. No claim about hearing.
Strict refits hold out both teams, tournament and map, no reserves.
Series bootstrap freezes fitted forecasts. No causal interpretation.

Primary: does actual report bearing improve signed first shooter MSE
over current hostile pose, alignment, prior and current static walls,
smokes, flash and 0.5s linear motion projections? That control already
has listener motion, friendly context and unsigned listener activity.
Include all no-fire and tied pair clocks at zero. Joint is summed
3-class Brier from clipped predicted membership and actor contrast.

Selection controls keep all message times and recipients constant,
varying only direction. Old/now replace the bearing with the vector
to the SAME emitter at the original death or pause. Nearest aims at
the closest living enemy at pause. Silent uses closest living opposing
player without that type of message in this half-second where possible
(else nearest). Also distinguish messages by original killer, others,
and high-speed rival motion without any requirement for sound. These
are hidden diagnostics, never player inputs. Move is a synthetic
bearing toward the fastest moving live opponent within report radius,
one per type per quarter regardless of actual messages. Geometry
and estimated report visibility are imperfect. Transient sight is
evaluated at 8Hz, no continuous guarantees. Line projections are
point tests, no navigation guarantee. Forecasts may overlap in time.

Exploratory selection controls: broadcast includes ALL opposing step
and gun events, same clock and bearing calculation, no radius or
friendly veto. Radius restores distance limits only. Trace adds range
and enemy alignment, speed and yaw at the update for actors with such
events, regardless of estimated audibility. Residual compares trace plus
actual versus trace alone. No candidate uses an actual future shot.
All refits share the basic unsigned proxy counts. A good score on
broadcast could reflect active opponents rather than a sound response.

Hit for signed results names the first shooter given a unique first
discharge. Half and long require at least .5s and 1s before either
of the two fires or experiences gun HP. Effective additionally requires
the first shooter deal damage before taking it and survive the horizon.
Calls select the first actual-model crossing per round. Hit is the
fraction correct for each model on the selected clocks, lead is median
seconds on successes; gain compares actual vs the named control.
The observed outcome can reflect a different enemy than the emitter.
"""

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from camelliaview16 import first
from dahliaview16 import load, norm
from history16 import OUT
from rotateroute16 import bootstrap
from salalbank16 import geometry
from tanzaniteview16 import dataset, fit


def error(v, yaw):
    angle = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return np.abs((angle - yaw + 180) % 360 - 180)


def describe(v, origin, current):
    old = error(v, origin)
    err = error(v, current)
    return np.stack([err < 45, err < 15, np.exp(-err / 30), np.exp(-old / 30), np.maximum(0, old - err) / 90], axis=-1)


def geometry_controls(d, z, t, x, e):
    unique, g = np.unique(e, return_inverse=True)
    poses = x[unique, 3:8].copy()
    future = poses[:, -1].copy()
    velocity = (future[:, :, :3] - poses[:, 2, :, :3]) * 2
    velocity[:, :, 2] = 0
    future[:, :, :3] += velocity * np.minimum(1, 125 / norm(velocity).clip(min=1))[:, :, None]
    poses = np.concatenate([poses, future[:, None]], axis=1)
    r = t["r"][unique]
    clock = t["seconds"][unique, None] + np.array([0, 0.125, 0.25, 0.375, 0.5, 0.5])
    # Smoke remains at the forecast time in projected geometry.
    views = geometry(d, poses, r, clock)
    ii = np.arange(len(e))
    context = []
    for p in z["i"].T:
        enemy = (p[:, None] // 5 != np.arange(10) // 5) & (poses[g, 4, :, 5] > 0)
        seen = views[g[:, None], np.arange(5), p[:, None], :, 3] > 0
        # Include also enemies who died during the 32 ticks.
        z["transient"] |= (seen & (p[:, None, None] // 5 != np.arange(10) // 5)).any((1, 2))
        here = views[g, 4, p]
        z["line"] |= (enemy & (here[:, :, 1] > 0) & (here[:, :, 2] == 0)).any(1)
        geom = []
        for j in [0, 4, 5]:
            out = views[g, j, p]
            incoming = views[g, j].transpose(0, 2, 1, 3)[ii, p]
            cur = poses[g, j]
            rel = cur[:, :, :3] - cur[ii, p, None, :3]
            proximity = out[:, :, 0]
            aim = out[:, :, 4]
            toward = incoming[:, :, 4]
            line = out[:, :, 1] * (1 - out[:, :, 2])
            speed = norm(cur[:, :, :3] - poses[g, 0, :, :3]).clip(0, 150) / 150
            feat = np.stack(
                [
                    line,
                    line * proximity,
                    line * aim,
                    line * toward,
                    incoming[:, :, 3],
                    out[:, :, 3],
                    out[:, :, 5] * line,
                    toward * aim * line,
                    aim * speed,
                    proximity * speed,
                ],
                axis=2,
            )
            nearest = np.where(enemy, norm(rel), np.inf).argmin(1)
            geom.extend([(feat * enemy[:, :, None]).max(1), feat[ii, nearest]])
        context.append(np.column_stack(geom))
    return np.stack(context, axis=1)


def alternate(z, t, x, e, ev):
    n = len(e)
    choices = ["actual", "old", "now", "nearest", "silent", "killer", "other", "move", "broadcast", "radius"]
    banks = {name: np.zeros((n, 2, 2, 2, 5), np.float32) for name in choices}
    action = np.zeros((n, 2, 2, 2, 5), np.float32)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    killer = t["i"][e]
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, _, gun, kind, _ = ev[a:b].T
        dt = tick - (z["tick"][j] - 32)
        keep = (dt > 0) & (dt <= 32) & (s >= 0) & (((kind == 2) & (gun == 1)) | (kind == 3))
        slots = s[keep]
        at = dt[keep]
        ch = (kind[keep] == 2).astype(int)
        cell = ch * 4 + (at - 1) // 8
        f = x[e[j]]
        ix = 3 + at // 8
        u = (at % 8)[:, None] / 8
        src = f[ix, slots, :3] * (1 - u) + f[np.minimum(7, ix + 1), slots, :3] * u
        for side, p in enumerate(z["i"][j]):
            enemy = (np.arange(10) // 5 != p // 5) & (f[7, :, 5] > 0)
            zero = f[3, p, 3]
            yaw = f[7, p, 3]
            delta = f[7, :, :3] - f[7, p, :3]
            dist = np.where(enemy, norm(delta), np.inf)
            near = dist.argmin()
            for q in [0, 1]:
                end = 5 + q * 2
                motion = f[end, :, :3] - f[end - 2, :, :3]
                speed = norm(motion)
                v = f[end, :, :3] - f[end, p, :3]
                for c, radius in enumerate([1100, 2000]):
                    available = enemy & (norm(v) <= radius) & (speed > 10)
                    if available.any():
                        fast = np.where(available, speed, -1).argmax()
                        banks["move"][j, side, c, q] = describe(v[fast], zero, yaw)
            vec = src - (f[ix, p, :3] * (1 - u) + f[np.minimum(7, ix + 1), p, :3] * u)
            close = (slots != p) & (norm(vec) <= np.where(ch, 2000, 1100))
            blocked = np.bincount(cell[close & (slots // 5 == p // 5)], minlength=8) > 0
            actual_enemy = slots // 5 != p // 5
            if actual_enemy.any():
                values = describe(vec, zero, yaw)
                for name, mask in [("broadcast", actual_enemy), ("radius", actual_enemy & close)]:
                    np.maximum.at(banks[name][j, side], (ch[mask], (at[mask] - 1) // 16), values[mask])
                q0 = slots[actual_enemy]
                distance = np.exp(-norm(vec[actual_enemy]) / 700)
                facing = np.exp(-error(-delta[q0], f[7, q0, 3]) / 25)
                aim = np.exp(-error(delta[q0], yaw) / 25)
                speed = norm(f[7, q0, :3] - f[3, q0, :3]).clip(0, 125) / 125
                trace = np.stack([distance, facing, aim * distance, aim * facing * distance, speed * distance], axis=1)
                np.maximum.at(action[j, side], (ch[actual_enemy], (at[actual_enemy] - 1) // 16), trace)
            active = close & ~blocked[cell]
            if not active.any():
                continue
            a0 = slots[active]
            c = ch[active]
            half = (at[active] - 1) // 16
            targets = []
            for typ in range(2):
                avail = enemy & ~np.isin(np.arange(10), slots[ch == typ])
                targets.append(np.where(avail, dist, np.inf).argmin() if avail.any() else near)
            variants = dict(
                actual=vec[active],
                old=f[3, a0, :3] - f[3, p, :3],
                now=delta[a0],
                nearest=np.broadcast_to(delta[near], (len(a0), 3)),
                silent=delta[np.array(targets)[c]],
            )
            for key, v in variants.items():
                val = describe(v, zero, yaw)
                np.maximum.at(banks[key][j, side], (c, half), val)
                if key == "actual":
                    for origin, ok in [("killer", a0 == killer[j]), ("other", a0 != killer[j])]:
                        np.maximum.at(banks[origin][j, side], (c[ok], half[ok]), val[ok])
    banks["trace"] = np.concatenate([banks["broadcast"], action], axis=-1)
    return banks


def design(d, z, f):
    t, ev = load()
    x = tracks(t)
    index = {(r, c): j for j, (r, c) in enumerate(zip(t["r"], t["tick"], strict=True))}
    e = np.array([index[k] for k in zip(z["r"], z["tick"] - 32, strict=True)])
    z.update(transient=np.zeros(len(e), bool), line=np.zeros(len(e), bool))
    extra = geometry_controls(d, z, t, x, e)
    x0 = f["observer"]
    control = np.concatenate([x0, extra], axis=2)
    raw = alternate(z, t, x, e, ev)

    def add(base, v):
        return np.concatenate([base, v.reshape(len(e), 2, -1)], axis=2)

    np.testing.assert_allclose(add(f["counts"], raw["actual"]), f["full"], atol=1e-6)
    z["killer_cue"] = raw["killer"].any((1, 2, 3, 4))
    z["other_cue"] = raw["other"].any((1, 2, 3, 4))
    forms = {key: add(control, v) for key, v in raw.items()}
    forms.update(control=control, step=add(control, raw["actual"][:, :, 0]), gun=add(control, raw["actual"][:, :, 1]))
    forms["plus"] = add(forms["trace"], raw["actual"])
    return forms


def stats(d, z, labels, results, signed, rows):
    r = z["r"]
    scopes = dict(
        all=r >= 0,
        blocked=~z["line"] & ~z["transient"],
        unseen=~z["transient"] & ~z["team"],
        step_only=z["activity"][:, :, 0].any(1) & ~z["activity"][:, :, 1].any(1),
        gun=z["activity"][:, :, 1].any(1),
        killer=z["killer_cue"] & ~z["other_cue"],
        other=z["other_cue"] & ~z["killer_cue"],
        lost=~z["same"],
        won_kill=z["same"],
    )
    for split, preds in results.items():
        for scope, keep in scopes.items():
            if split != "strict" and scope != "all":
                continue
            ci = bootstrap(d, r[keep])
            for j, (label, truth) in enumerate(labels.items()):
                if scope != "all" and label != "first":
                    continue
                obs = signed[keep, j]
                fired = obs != 0
                a = preds["actual"][0][keep, j]
                for ref in preds:
                    if (
                        ref in ("actual", "plus")
                        or (scope != "all" and ref not in ("control", "nearest", "now"))
                        or (label != "first" and ref not in ("control", "now", "nearest"))
                    ):
                        continue
                    b = preds[ref][0][keep, j]
                    aa = (a - obs) ** 2
                    bb = (b - obs) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=label,
                            ref=ref,
                            n=len(obs),
                            events=fired.sum(),
                            base=bb.mean(),
                            mse=aa.mean(),
                            hit=(np.sign(a[fired]) == obs[fired]).mean(),
                            control=(np.sign(b[fired]) == obs[fired]).mean(),
                            **ci(bb - aa),
                        )
                    )
                    if scope == "all" and ref in ("control", "now"):
                        errors = []
                        for key in ["actual", ref]:
                            delta = preds[key][1][:, :, j] - truth
                            errors.append((delta**2).sum(1) + (delta.sum(1)) ** 2)
                        rows.append(
                            dict(
                                split=split,
                                scope="joint",
                                task=label,
                                ref=ref,
                                n=len(obs),
                                events=fired.sum(),
                                base=errors[1].mean(),
                                mse=errors[0].mean(),
                                **ci(errors[1] - errors[0]),
                            )
                        )


def residual(d, z, labels, results, signed, rows):
    r = z["r"]
    ci = bootstrap(d, r)
    for split, preds in results.items():
        for j, label in enumerate(labels):
            for source, ref in [("plus", "trace"), ("broadcast", "control"), ("trace", "control"), ("plus", "actual")]:
                y = signed[:, j]
                a = (preds[source][0][:, j] - y) ** 2
                b = (preds[ref][0][:, j] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope="residual_" + source,
                        task=label,
                        ref=ref,
                        n=len(y),
                        events=(y != 0).sum(),
                        mse=a.mean(),
                        base=b.mean(),
                        **ci(b - a),
                    )
                )


def calls(d, z, y, preds, rows):
    r = z["r"]
    p = preds["actual"][1][:, :, 0]
    actor = p.argmax(1)
    score = p.max(1)
    ix = np.arange(len(r))
    for cut in (0.3, 0.5):
        a = first(r, z["tick"], score, score >= cut)
        correct = y["first"][ix, actor]
        for ref in ("actual", "control", "now", "nearest"):
            other = preds[ref][1][:, :, 0]
            pick = other[a].argmax(1)
            hits = y["first"][a, pick]
            h = a[hits]
            hh = pick[hits]
            rows.append(
                dict(
                    split="calls",
                    scope="same_clocks",
                    task="first",
                    ref=ref,
                    cut=cut,
                    n=len(a),
                    events=hits.sum(),
                    hit=hits.mean(),
                    pred=other[a, pick].mean(),
                    effective=y["effective"][h, hh].sum(),
                    late=(z["clean"][h] >= 64).sum(),
                    lead=np.median(z["fire"][h, hh]) / 64,
                    **bootstrap(d, r[a])(correct[a].astype(float) - hits),
                )
            )
        if cut == 0.3:
            base = preds["control"][1][ix, actor, 0]
            diff = score - base
            for mask in [correct & (z["clean"] >= 64), correct & y["effective"][ix, actor], ~correct]:
                sel = a[mask[a] & ~z["transient"][a]]
                if not len(sel):
                    continue
                j = sel[diff[sel].argmax()]
                row = d.iloc[r[j]]
                print(
                    row.pair,
                    row["map"],
                    row["round"],
                    r[j],
                    z["tick"][j],
                    z["i"][j] + 1,
                    z["i"][j, actor[j]] + 1,
                    "p",
                    round(score[j], 4),
                    "base",
                    round(base[j], 4),
                    "fire",
                    z["fire"][j],
                    "lag",
                    z["lag"][j],
                    "effective",
                    z["effective"][j],
                    "source",
                    z["source"][j],
                    "cue",
                    z["activity"][j].astype(int).ravel(),
                    flush=True,
                )


def main():
    d, z, f, y = dataset()
    print("base", len(z["r"]), flush=True)
    forms = design(d, z, f)
    print("design", len(forms), flush=True)
    labels = {k: y[k] for k in ["first", "half", "long", "effective"]}
    results, signed = fit(d, z, forms, labels)
    rows = []
    stats(d, z, labels, results, signed, rows)
    residual(d, z, labels, results, signed, rows)
    calls(d, z, y, results["strict"], rows)
    pd.DataFrame(rows).to_csv(OUT / "anataseview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
