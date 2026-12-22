"""Riebeckite. Can signed movement forecasts anticipate a later contact?

Development replay analysis. Crocidolite sample and clock. A quiet
responder close to a friendly shooter has no estimated screen at impact
or 16 ticks earlier. The sole estimated rival on the shooter's screen
gun-kills that ally within 32 ticks of impact. Read 16 ticks past the
first regular four-tick checkpoint on or after death, requiring an open
round, living responder and killer and no measured screen to the killer
yet. One row per responder and fallen ally. Spectator selection cannot
trigger player advice. No killer state or identity enters predictors.

Project responder movement at 32 ticks past reading, stopping before
walls. Use static geometry and smoke frozen at reading. Count newly
accessible probes also clear from the final sampled friendly shooter's
eye. Use eight depths from 96 through 1800 units along that player's
last sampled gaze. The narrow bank offsets the eight points 64 units
left or right horizontally. Add parallel offsets of 128 and 192 and
yaw rotations of 5, 10, 20 and 30 degrees in either direction. Wide
combines all six added pairs by summing their counts on each side,
excluding the original 64. Preferred means strictly more new points.
No verified communication, physical walkability, perception or causation.

Competing states at 32 ticks prioritize Early, the first estimated
screen of the killer by that deadline. If none, either death or round
end by then means Closed. Otherwise Open. Only Open has a late contact
opportunity. Late means first measured screen strictly after 32 and by
64 ticks after reading. Reply requires Late and a first post-reading
shot strictly after sight by 64. Trade requires Open and killing the
same rival by 96 ticks after ally death or earlier round end. Follow
requires Late then Trade strictly later. Any_trade ignores intermediate
state. Survival and win follow Crocidolite. Move requires at least 24
units of lateral rival displacement from the reading at tick 32,
along the horizontal axis perpendicular to the fallen shooter's gaze.
Opening and Opposite use the observed movement sign versus preferred
side among Open, no ties. These are descriptive comparisons.

Multi is Ferberite's direct friendly model. Wide adds unsigned symmetric
opening counts. Orient adds Crocidolite cues signed by preferred side.
All forecast features use friendly states, public counts, projected
coverage and anonymous gunfire sectors only. Stage uses Wide to forecast
Early and Closed given no Early, then an Open movement probability,
and Crocidolite's regularized sign among movers. The latter trains on
living rivals including those seen early. Risk_sign restricts this to
Open. Fit outcomes with pooled state offsets in training, including a
signed alignment between realized movement and projected opening.
At prediction enumerate all possible states without any true future.
Equal uses identical gates and outcomes but splits direction equally.
Flip inverts held signs. Wall limits motion direction to geometry,
Old substitutes older gunfire reports. Narrow and Fan use only the
64-unit or angular opening preferences, Back reverses projected motion.

In a follow-up to the small Stage updates, Tilt and Tight train only
on Open for the movement contrast. Impose one separation term at
scale 16 instead of 4, reducing its ridge penalty by a factor of 16.
Use the direct Multi forecast plus the difference between signed
and evenly split probabilities implied by this conditional model,
weighted by predicted Open and movement. Clip to probability limits.
Tilt uses wide preference and Tight uses narrow. Shrunk divides
Multi's nonconstant predictors by two, i.e. fourfold ridge penalty.
Impact records absolute changes to downstream estimates. Orientation
is a retrospective sign calibration check among Open movers only.

Primary is signed Stage vs Equal on Late for all responders. All other
comparisons are exploratory. Strict excludes both teams, event and map.
Teams permits map. Maps excludes just map. First uses first qualifying
death per round. Brier intervals resample series 5000 times at fixed
predictions. Positive gain favors model over reference. Contrast
intervals recompute both sample means over 5000 series draws. They
do not control for selection. Calls take the first crossing per round,
then highest score then first row. Lead is median seconds to sampled
sight or measured event among hits. Examples show impact tick and
relative times in ticks at 64 Hz with one-based friendly slots.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from crocidoliteview16 import (
    DIST,
    OUT,
    TriangleMesh,
    bootstrap,
    clouds,
    data,
    eye,
    first,
    folds,
    logits,
    paths,
    pose,
    ray,
    reflected,
    rtcore_scene,
    scale,
    visibility,
)
from scipy.special import expit

FILE = OUT / "riebeckiteview.csv"
KEYS = ("late", "reply", "trade", "follow", "line", "any_trade", "survive", "win")
LAYOUTS = ("narrow", "medium", "far", "a5", "a10", "a20", "a30")


def openings(d, t, main):
    with np.load(OUT / "yarrowbaygrid-local.npz") as f:
        bank = dict(x=f["x"][t["grid"]], off=f["off"])
    at = t["when"]
    actor = pose(bank, t, at, t["i"])
    previous = pose(bank, t, at - 12, t["i"])
    start = eye(actor)
    velocity = (start - eye(previous)) * 64 / 12
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    yaw = np.deg2rad(ally[:, 3])
    axis = np.c_[-np.sin(yaw), np.cos(yaw), np.zeros(len(at))]
    sponsor = eye(ally)
    central = sponsor[:, None] + ray(ally)[:, None] * DIST[None, :, None]
    f = d.iloc[t["r"]].reset_index(drop=True)
    f["seconds"] = main[:, 4]
    smoke = clouds(f)
    count = np.zeros((len(at), 7, 2, 2), int)
    for name, ix in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = start[ix]
        forward = paths(scene, a, velocity[ix])[:, 3]
        back = paths(scene, a, -velocity[ix])[:, 3]
        origins = np.stack([sponsor[ix], a, forward, back], axis=1)
        for k, span in enumerate((64, 128, 192, 5, 10, 20, 30)):
            for j, side in enumerate((1, -1)):
                if k < 3:
                    pts = central[ix] + side * span * axis[ix, None]
                else:
                    moved = ally[ix].copy()
                    moved[:, 3] += side * span
                    pts = sponsor[ix, None] + ray(moved)[:, None] * DIST[None, :, None]
                clear = visibility(scene, smoke, ix, pts, origins)
                new = clear[:, 2:] & (clear[:, 0:1] & ~clear[:, 1:2])
                count[ix, k, j] = new.sum(2)
        del mesh, scene, tri
    gap = count[:, :, 0] - count[:, :, 1]
    np.testing.assert_array_equal(gap[:, 0, 0], t["gap"])
    totals = count[:, :, :, 0].sum(2)
    gaps = dict(zip(LAYOUTS, gap[:, :, 0].T, strict=True))
    gaps.update(
        wide=gap[:, 1:, 0].sum(1), fan=gap[:, 3:, 0].sum(1), parallel=gap[:, 1:3, 0].sum(1), back=gap[:, 1:, 1].sum(1)
    )
    t["reachable"] = totals[:, 1:].sum(1) > 0
    t["width"] = totals[:, 1:].sum(1)
    t["wide"] = np.sign(gaps["wide"])
    t["new_only"] = (t["wide"] != 0) & (t["gap"] == 0)
    t["conflict"] = t["wide"] * t["gap"] < 0
    wide = np.c_[main, totals, np.abs(gap[:, :, 0]), np.abs(gaps["wide"]), t["width"]]
    return gaps, wide


def prepare():
    d, t, y, main, x, labels = data()
    gaps, wide = openings(d, t, main)
    check = t["when"] + 32
    early = t["line"] <= check
    stop = np.minimum.reduce([t["remaining"], t["loss"], t["foe_loss"]])
    closed = ~early & (stop <= check)
    active = ~(early | closed)
    late = (~early) & y["line"]
    assert (late <= active).all()
    assert (active <= labels[32]["alive"]).all()
    move = labels[32]["move"]
    t.update(
        early=early,
        closed=closed,
        active=active,
        move=move,
        drift=labels[32]["drift"],
        first_self=closed & (stop == t["loss"]),
        first_foe=closed & (stop == t["foe_loss"]),
        first_end=closed & (stop == t["remaining"]),
    )
    trade = active & y["trade"]
    v = dict(
        late=late,
        reply=late & y["ordered"],
        trade=trade,
        follow=late & trade & (t["foe_loss"] > t["line"]),
        line=y["line"],
        any_trade=y["trade"],
        survive=y["survive"],
        win=y["win"],
    )
    assert not (trade & (t["foe_loss"] <= check)).any()
    print(
        "states",
        early.sum(),
        closed.sum(),
        active.sum(),
        "width",
        [(k, int((m != 0).sum())) for k, m in gaps.items()],
        flush=True,
    )
    return d, t, v, main, x, gaps, wide


def probability(x, target, tr, penalty=1):
    a, b = scale(x, tr, ~tr)
    a[:, 1:] /= penalty
    b[:, 1:] /= penalty
    beta = logits(a, target[tr].astype(float), steps=22)
    out = np.empty(target.shape, float)
    out[tr] = expit(a @ beta)
    out[~tr] = expit(b @ beta)
    return out


def conditional(a, b, y, training, held, state, side):
    # Enumerate no move, positive, negative, early sight and closure.
    base = np.array([[0, 0, 0, 0], [4, 4, 0, 0], [4, -4, 0, 0], [0, 0, 6, 0], [0, 0, 0, 6]], float)
    bank = np.broadcast_to(base[None], (len(state), 5, 4)).copy()
    bank[:, :, 1] *= side[:, None]
    selected = bank[np.arange(len(state)), state]
    beta = logits(np.c_[a, selected[training]], y[training], steps=22)
    p = expit((b @ beta[:-4])[:, None, :] + bank[held] @ beta[-4:])
    # Guaranteed states for contact and opportunity-qualified trade.
    p[:, 3:, :4] = 0
    p[:, 3, 4] = 1
    p[:, 4, 4] = 0
    p[:, :3, 4] = p[:, :3, 0]
    p[:, :3, 5] = p[:, :3, 2]
    return p


def fit(d, t, v, main, x, gaps, wide):
    group, cv = folds(d, t["r"])
    y = np.column_stack([v[k] for k in KEYS]).astype(float)
    active = t["active"]
    early = t["early"]
    move = t["move"]
    moved = move != 0
    state = np.select([early, t["closed"], move > 0, move < 0], [3, 4, 1, 2], 0)
    direct = np.c_[wide, x["full"] * t["wide"][:, None], np.abs(x["full"])]
    common = np.c_[main, np.abs(x["full"])]
    results = {}
    for split, parts in cv.items():
        scores = {}
        diag = {}
        for a, b in parts:
            tr, te = a[group], b[group]
            assert not (tr & te).any()

            def store(name, value, bank=scores, te=te):
                output = bank.setdefault(name, np.full((len(te), value.shape[1]), np.nan))
                assert np.isnan(output[te]).all()
                output[te] = value

            for name, matrix in dict(multi=main, wide=wide, orient=direct).items():
                store(name, probability(matrix, y, tr)[te])
            store("shrunk", probability(main, y, tr, 2)[te])
            open_first = probability(wide, early[:, None], tr)[te, 0]
            closure = probability(wide, t["closed"][:, None], tr & ~early)[te, 0]
            open_prob = (1 - open_first) * (1 - closure)
            moving = probability(common, moved[:, None], tr & active, 3)[te, 0]
            sign = reflected(x["full"], tr & moved, move, 3)[te]
            angles = dict(
                stage=sign,
                equal=np.full(len(sign), 0.5),
                flip=1 - sign,
                risk_sign=reflected(x["full"], tr & moved & active, move, 3)[te],
                wall=reflected(x["wall"], tr & moved, move, 3)[te],
                old=reflected(x["old"], tr & moved, move, 3)[te],
            )
            wobble = open_prob * moving * (sign - 0.5)
            for name, key in (("tilt", "wide"), ("tight", "narrow")):
                p, _ = perturb(scores, main, tr, te, active, move, y, np.sign(gaps[key]), wobble)
                store(name, p)
            store("gate", np.c_[open_first, (1 - open_first) * closure, open_prob, moving, sign], bank=diag)
            u, w = scale(wide, tr, te)
            for key in ("wide", "narrow", "fan", "parallel", "back"):
                s = np.sign(gaps[key])
                q = conditional(u, w, y, tr, te, state, s)
                modes = angles if key == "wide" else {key: sign, key + "_equal": angles["equal"]}
                for name, pos in modes.items():
                    law = np.c_[
                        open_prob * (1 - moving),
                        open_prob * moving * pos,
                        open_prob * moving * (1 - pos),
                        open_first,
                        (1 - open_first) * closure,
                    ]
                    np.testing.assert_allclose(law.sum(1), 1, atol=1e-10)
                    store(name, (q * law[:, :, None]).sum(1))
                if key == "wide":
                    store("effect", q[:, 1] - q[:, 2], bank=diag)
                    store("sign", np.column_stack(list(angles.values())), bank=diag)
        assert all(np.isfinite(p).all() for p in [*scores.values(), *diag.values()])
        assert all((p >= -1e-8).all() and (p <= 1 + 1e-8).all() for p in scores.values())
        results[split] = scores, diag
        print(
            split,
            "late",
            {k: round(float(np.mean((y[:, 0] - p[:, 0]) ** 2)), 7) for k, p in scores.items()},
            flush=True,
        )
    return results


def compare(d, t, v, gaps, result, rows):
    r = t["r"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    first_rows = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    wide = t["wide"] != 0
    groups = dict(
        all=r >= 0,
        first=first_rows,
        wide=wide,
        reachable=t["reachable"],
        new=t["new_only"],
        narrow=t["gap"] != 0,
        conflict=t["conflict"],
        ct=t["side"] == 1,
        t=t["side"] == 0,
        large=t["width"] >= 6,
        no_tie=wide & t["active"],
        early=t["early"],
        closed=t["closed"],
        active=t["active"],
        high=wide & (t["width"] >= 6),
    )
    for scope, m in groups.items():
        meta = dict(scope=scope, n=m.sum(), rounds=len(np.unique(r[m])))
        rows.append(
            dict(
                kind="counts",
                **meta,
                **{k: v[k][m].sum() for k in KEYS},
                **{k: t[k][m].sum() for k in ("early", "closed", "active", "first_self", "first_foe", "first_end")},
                movers=(t["active"][m] & (t["move"][m] != 0)).sum(),
            )
        )
        if m.sum() < 70 or scope in ("early", "closed", "active", "no_tie"):
            continue
        ci = bootstrap(d, r[m])
        for split, (models, aux) in result.items():
            if split != "strict" and scope not in ("all", "wide"):
                continue
            for model, ref in (
                ("stage", "equal"),
                ("stage", "wide"),
                ("stage", "multi"),
                ("stage", "orient"),
                ("stage", "flip"),
                ("stage", "old"),
                ("stage", "wall"),
                ("stage", "back"),
                ("risk_sign", "equal"),
                ("stage", "risk_sign"),
                ("stage", "fan"),
                ("stage", "narrow"),
                ("narrow", "narrow_equal"),
                ("fan", "fan_equal"),
                ("parallel", "parallel_equal"),
                ("back", "back_equal"),
                ("wide", "multi"),
                ("tilt", "multi"),
                ("tight", "multi"),
                ("shrunk", "multi"),
            ):
                if (
                    scope not in ("all", "wide", "first")
                    and ref not in ("equal", "wide")
                    and not (scope in ("new", "narrow") and model in ("tilt", "tight"))
                ):
                    continue
                outcomes = (
                    KEYS
                    if ref in ("equal", "wide", "multi", "orient") and scope in ("all", "wide")
                    else ("late", "trade")
                )
                for k in outcomes:
                    j = KEYS.index(k)
                    p = models[model][m, j]
                    q = models[ref][m, j]
                    target = v[k][m]
                    a = (p - target) ** 2
                    b = (q - target) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            split=split,
                            **meta,
                            target=k,
                            model=model,
                            ref=ref,
                            score=a.mean(),
                            base=b.mean(),
                            pred=p.mean(),
                            observed=target.mean(),
                            hits=target.sum(),
                            **ci(b - a),
                        )
                    )
            if scope not in ("all", "wide", "first"):
                continue
            first_p, closed_p, open_p, moving, sign = aux["gate"].T
            for target, actual, p, eligible in (
                ("early", t["early"], first_p, m),
                ("closed", t["closed"], closed_p, m),
                ("open", t["active"], open_p, m),
                ("shift", t["active"] & (t["move"] != 0), open_p * moving, m),
                ("sign", t["move"] > 0, sign, m & t["active"] & (t["move"] != 0)),
            ):
                val = p[eligible]
                truth = actual[eligible]
                rows.append(
                    dict(
                        kind="gate",
                        scope=scope,
                        split=split,
                        target=target,
                        n=len(val),
                        pred=val.mean(),
                        observed=truth.mean(),
                        score=np.mean((val - truth) ** 2),
                        hits=((val > 0.5) == truth).sum(),
                    )
                )
            if scope == "wide":
                shift = t["active"] & (t["move"] != 0) & m
                truth = (t["move"][shift] * t["wide"][shift] > 0).astype(float)
                facing = np.where(t["wide"] > 0, sign, 1 - sign)[shift]
                rows.append(
                    dict(
                        kind="alignment",
                        scope=scope,
                        split=split,
                        n=shift.sum(),
                        pred=facing.mean(),
                        observed=truth.mean(),
                        hits=((facing > 0.5) == truth).sum(),
                        score=np.mean((facing - truth) ** 2),
                        **bootstrap(d, r[shift])(0.25 - (facing - truth) ** 2),
                    )
                )
    # Alignments are retrospective. The groups are not matched.
    _, series = np.unique(d.series.to_numpy()[r], return_inverse=True)
    size = series.max() + 1
    rng = np.random.default_rng(160419)
    draws = rng.multinomial(size, np.ones(size) / size, 5000)

    def total(m):
        return draws @ np.bincount(series, m, minlength=size)

    for key, gap in gaps.items():
        match = np.sign(gap) * t["move"]
        for scope, m in dict(all=t["active"], first=t["active"] & first_rows, new=t["active"] & t["new_only"]).items():
            if scope != "all" and key != "wide":
                continue
            a = m & (match > 0)
            b = m & (match < 0)
            if min(a.sum(), b.sum()) < 5:
                continue
            ca = total(a)
            cb = total(b)
            valid = (ca > 0) & (cb > 0)
            for target in ("late", "reply", "trade", "follow", "win"):
                actual = v[target]
                draws_a = total(a & actual)[valid] / ca[valid]
                draws_b = total(b & actual)[valid] / cb[valid]
                low, high = np.quantile(draws_a - draws_b, [0.025, 0.975])
                rows.append(
                    dict(
                        kind="contrast",
                        scope=scope,
                        target=target,
                        model=key,
                        n=a.sum(),
                        other=b.sum(),
                        hits=actual[a].sum(),
                        other_hits=actual[b].sum(),
                        score=actual[a].mean(),
                        base=actual[b].mean(),
                        gain=actual[a].mean() - actual[b].mean(),
                        low=low,
                        high=high,
                    )
                )


def alerts(d, t, v, res, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    scores, aux = res
    for target, cuts in (
        ("late", (0.05, 0.10, 0.15, 0.20, 0.30)),
        ("trade", (0.04, 0.08, 0.12, 0.16)),
        ("reply", (0.05, 0.1, 0.15)),
    ):
        j = KEYS.index(target)
        for name in ("stage", "equal", "wide"):
            q = scores[name][:, j]
            for scope, m in dict(all=r >= 0, wide=t["wide"] != 0).items():
                meta = dict(target=target, scope=scope, model=name, rounds=len(np.unique(r[m])))
                for lo, hi in pairwise((0, 0.02, 0.05, 0.10, 0.15, 0.2, 0.3, 0.5, 1.01)):
                    ids = (q >= lo) & (q < hi) & m
                    if ids.any():
                        rows.append(
                            dict(
                                kind="bin",
                                **meta,
                                cut=lo,
                                n=ids.sum(),
                                pred=q[ids].mean(),
                                observed=v[target][ids].mean(),
                            )
                        )
                for cut in cuts:
                    idx = first(r, clock, q, m & (q >= cut))
                    if not len(idx):
                        continue
                    hit = idx[v[target][idx]]
                    field = {"late": "line", "trade": "foe_loss", "reply": "answer"}[target]
                    lead = (t[field][hit] - t["when"][hit]) / 64
                    rows.append(
                        dict(
                            kind="call",
                            **meta,
                            cut=cut,
                            n=len(idx),
                            hits=len(hit),
                            miss=len(idx) - len(hit),
                            pred=q[idx].mean(),
                            observed=len(hit) / len(idx),
                            lead=np.median(lead) if len(hit) else np.nan,
                            early=t["early"][idx].sum(),
                            closed=t["closed"][idx].sum(),
                            active=t["active"][idx].sum(),
                            **{k: v[k][idx].sum() for k in KEYS},
                        )
                    )
                    if (scope, target, cut, name) != ("wide", "late", 0.10, "stage"):
                        continue
                    match = t["wide"] * t["move"]
                    for label, ok in dict(
                        follow=v["follow"],
                        reply=v["reply"] & (match > 0),
                        opposite=v["late"] & (match < 0),
                        miss=t["active"] & ~v["late"],
                        closed=t["closed"],
                        early=t["early"],
                    ).items():
                        sub = idx[ok[idx]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(q[sub] - scores["equal"][sub, j])]
                        ex = d.iloc[r[a]]
                        print(
                            "example",
                            label,
                            ex.pair,
                            ex["map"],
                            ex["round"],
                            int(t["tick"][a]),
                            "CT" if t["side"][a] else "T",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            {k: round(float(scores[k][a, 0]), 5) for k in ("wide", "stage", "equal")},
                            np.round(aux["gate"][a], 4).tolist(),
                            {
                                k: int(t[k][a])
                                for k in ("death", "when", "wide", "gap", "move", "line", "answer", "foe_loss", "loss")
                            },
                            {k: int(v[k][a]) for k in ("late", "reply", "trade", "survive", "win")},
                            flush=True,
                        )


def perturb(matrices, main, tr, te, active, move, y, side, weight):
    # Retrain on Open with a weaker penalty for signed differences.
    use = tr & active
    z, w = scale(main, use, te)
    matter = move[use]
    extra = np.c_[6 * (matter != 0), 16 * matter * side[use]]
    coef = logits(np.c_[z, extra], y[use], steps=22)
    base = w @ coef[:-2] + 6 * coef[-2]
    swing = 16 * side[te, None] * coef[-1]
    delta = (expit(base + swing) - expit(base - swing)) * weight[:, None]
    return np.clip(matrices["multi"][te] + delta, 0, 1), delta


def attribution(d, t, v, results, rows):
    # Directional shift only. Compare the magnitude to the underlying event rate.
    for split, (scores, aux) in results.items():
        opened = t["wide"] != 0
        for scope, m in dict(wide=opened, narrow=t["gap"] != 0, new=t["new_only"]).items():
            for name, base in (("stage", "equal"), ("tilt", "multi"), ("tight", "multi")):
                for k in ("late", "trade", "line", "win"):
                    j = KEYS.index(k)
                    inc = scores[name][m, j] - scores[base][m, j]
                    rows.append(
                        dict(
                            kind="impact",
                            scope=scope,
                            model=name,
                            target=k,
                            split=split,
                            n=m.sum(),
                            pred=scores[name][m, j].mean(),
                            observed=v[k][m].mean(),
                            mean_change=inc.mean(),
                            absolute=np.abs(inc).mean(),
                            p95=np.quantile(np.abs(inc), 0.95),
                            maximum=np.abs(inc).max(),
                        )
                    )
        # Estimate sign reliability on the crucial subset open and moving.
        for scope, g in dict(narrow=t["gap"], wide=t["wide"], new=t["wide"] * t["new_only"]).items():
            m = t["active"] & (g != 0) & (t["move"] != 0)
            direction = (t["move"][m] * g[m] > 0).astype(float)
            prob = np.where(g[m] > 0, aux["gate"][m, 4], 1 - aux["gate"][m, 4])
            for lo, hi in pairwise((0, 0.4, 0.45, 0.5, 0.55, 0.6, 1.01)):
                choose = (prob >= lo) & (prob < hi)
                if choose.any():
                    rows.append(
                        dict(
                            kind="orientation",
                            scope=scope,
                            split=split,
                            cut=lo,
                            n=choose.sum(),
                            pred=prob[choose].mean(),
                            observed=direction[choose].mean(),
                            late=v["late"][m][choose].sum(),
                            trade=v["trade"][m][choose].sum(),
                        )
                    )


def main():
    d, t, v, main, x, gaps, wide = prepare()
    result = fit(d, t, v, main, x, gaps, wide)
    rows = []
    compare(d, t, v, gaps, result, rows)
    alerts(d, t, v, result["strict"], rows)
    attribution(d, t, v, result, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "target", "model", "ref", "split", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and scope=='all' and target=='late' and split=='strict'")[
            ["model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
