"""Aegirine. Why could a 125 ms older forecast predict a later peek?

Offline development study from Arfvedsonite. At a fresh impact take
a quiet responder without measured enemy sight now or 16 ticks before,
and a nearby friendly shooter who falls to the only rival in their
estimated view within 32 ticks. One case per responder and fallen
shooter. Zero is the first regular four-tick sample on or after death.
Study +32, +40 and +48 separately, requiring both responder and rival
alive, round open and no same-rival screen measured by that reading.
Require prior Arfvedsonite readings and their velocity lags. These
are spectator landmarks unsuitable for live advice. No rival state,
identity or future pose enters forecast features. Earlier models are
refit on that landmark's cohort, not evaluated as earlier live rules.

Line denotes first same-rival screen over the next 32 ticks, accounting
for smoke, flash, walls, framing and scope. Fire requires a gunshot by
that horizon. Reply requires the first post-reading shot strictly after
sight by that horizon. Trade is a gun kill on that rival through 96
ticks after ally death or earlier round end. Win per responder. A later
shot need not target the rival. No claim of awareness, communication,
input keys, intent or causation.

Current repeats Ferberite Multi, using recent friendly poses, public
counts, anonymous gun estimates and shared coverage along a fallen
ally's final sampled gaze through smoke. Previous uses inputs eight
ticks older. Slow means horizontal speed of at least 100 units/s over
the earlier eight ticks and no more than 60 percent of that speed in
the latest eight ticks. Fast compares those who maintained more speed
after the same threshold. Reverse means negative dot product of the
two displacements. Quiet means no responder shots since impact and
no lost HP since that snapshot. These are demo proxies, not verified
counter-strafes.

Project the most recent 12 ticks of horizontal velocity for up to a
second, capping speed at 256 and stopping before walls. Carry replaces
only this velocity for projected coverage with its value eight ticks
ago, retaining the current eye, facing, smoke, movement descriptors
and gun inputs. Coast applies Carry on Slow cases only. Brisk applies
it on Fast cases instead. Short and Long use 4 and 20 tick velocity
windows. Back reverses Carry. Motion adds two speeds and changes in
speed and direction to Current. Path errors compare horizontal predicted
eye position against exact 16-tick future poses when still alive in
an open round. Actual future poses serve only as diagnostic targets.
Mean distance differences use game units. Slow minus Fast contrasts
are descriptive. Residual subtracts held Previous risks from each
outcome, then compares group means. Intervals resample entire series
and recompute means. Weighted contributions divide summed gains by
the full reading count rather than the selected subset size.

Primary is Coast vs Current at +48 on Line. Other comparisons and
strata exploratory. For +48 strict refits, compute exact Shapley
attribution of the Brier gain of Current over Previous using every
combination of five blocks. Status covers public and friendly counts,
resources, damage and shooting. Motion covers pose, spacing, turns
and velocity. Static covers fixed sightline geometry. Projection
covers projected geometry at all six times. Sound covers gun counts
and bearings. Hybrid inputs can be physically inconsistent. These
are sensitivity checks only, including in subgroups of held rows.

An exploratory follow-up after attribution tested stale blocks at
fixed reading. Retained takes projected coverage and gun features
from Previous. Geometry and Gun carry one block each. Blend averages
all features before fitting. Pool versions fit together on the three
available landmarks with a linear clock feature and the same penalty,
keeping every reading of a demo in one fold. Each landmark is weighted
per case. Their target windows overlap. Report scores separately on
these same development cohorts. No independent confirmation.

Strict excludes both teams, event and map. Teams allows map. Maps
excludes only map. Tantalite ridge logistic models use training scales
only. Gains equal reference minus model Brier, intervals resample whole
series 5000 times at fixed predictions. First takes the first eligible
death per round. Calls keep first crossing per round then highest score
then first row. Lead is seconds from the evaluation landmark on hits.
Examples are impact tick and relative ticks at 64 Hz, one-based slots.
"""

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from ferberiteview16 import (
    DIST,
    OUT,
    TriangleMesh,
    angular,
    bootstrap,
    clouds,
    design,
    events,
    eye,
    features,
    first,
    folds,
    history,
    load,
    logits,
    norm,
    paths,
    pose,
    ray,
    read,
    rtcore_scene,
    scale,
    subset,
    summarize_path,
    visibility,
)
from scipy.special import expit

FILE = OUT / "aegirineview.csv"
AGES = (24, 32, 40, 48)
KEYS = ("line", "fire", "reply", "trade", "win")
BLOCKS = dict(
    status=np.arange(25),
    motion=np.arange(25, 43),
    static=np.arange(43, 53),
    projection=np.r_[53:61, 66:78],
    sound=np.arange(61, 66),
)


def prepare():
    ds = load()
    d = ds[0]
    z = read()
    base = design(ds, z)
    initial = history(base, z)
    keep = np.ones(len(base["r"]), bool)
    picks = []
    for age in (16, 24, 32, 36, 40, 44, 48):
        at = base["clock"] + age
        keep &= (base["loss"] > at) & (base["foe_loss"] > at) & (base["remaining"] > at) & (base["line"] > at)
        for lag in (0, 12):
            keep &= pose(initial, base, at - lag, base["i"])[:, 5] > 0
        keep &= pose(initial, base, at, base["opponent"])[:, 5] > 0
        if age in AGES:
            picks.append(np.flatnonzero(keep))
    del initial
    sizes = [len(v) for v in picks]
    print("cohorts", sizes, flush=True)
    q = subset(base, np.concatenate(picks))
    q["when"] = q["clock"] + np.repeat(AGES, sizes)
    bank = history(q, z)
    targets = events(ds, q)
    forms = features(ds, q, z, bank)
    x = alternatives(d, q, bank, forms["gun"])
    panels = {}
    offset = sizes[0]
    for j, age in enumerate(AGES[1:], 1):
        prev = np.searchsorted(picks[j - 1], picks[j])
        np.testing.assert_array_equal(picks[j - 1][prev], picks[j])
        old = prev + offset - sizes[j - 1]
        ix = np.arange(sizes[j]) + offset
        t = subset(q, ix)
        y = subset(targets, ix)
        shot = t["answer"] <= t["when"] + 32
        y.update(line=y["early"], fire=shot, reply=y["ordered"] & shot)
        t.update(old_projects=q["projects"][old], old_slow=q["slow"][old])
        models = subset(x, ix)
        models["previous"] = x["current"][old]
        panels[age] = t, y, models
        offset += sizes[j]
    return d, panels


def alternatives(d, t, bank, gun):
    n = len(t["r"])
    at = t["when"]

    def person(offset):
        return pose(bank, t, at + offset, t["i"])

    pos = person(0)
    location = eye(pos)
    heading = ray(pos)

    def velocity(first, last):
        left = person(first)
        right = person(last)
        bad = (left[:, 5] <= 0) | (right[:, 5] <= 0)
        assert not bad.any()
        v = (eye(right) - eye(left)) * 64 / (last - first)
        v[:, 2] = 0
        return v

    recent = velocity(-8, 0)
    prior = velocity(-16, -8)
    s0 = norm(prior)
    s1 = norm(recent)
    dot = (prior * recent).sum(1)
    cosine = dot / (s0 * s1).clip(1)
    slow = (s0 >= 100) & (s1 <= 0.6 * s0)
    fast = (s0 >= 100) & ~slow
    reverse = (s0 >= 100) & (dot < 0)
    t.update(
        s0=s0,
        s1=s1,
        slow=slow,
        fast=fast,
        reverse=reverse,
        stop=slow & (s1 <= 35),
        quiet=~t["volley"] & (gun[:, 19] == 0),
    )
    speeds = dict(current=velocity(-12, 0), carry=velocity(-20, -8), short=velocity(-4, 0), long=velocity(-20, 0))
    speeds["back"] = -speeds["carry"]
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    f = d.iloc[t["r"]].reset_index(drop=True)
    f["seconds"] = gun[:, 4]
    cloud = clouds(f)
    project = {k: np.zeros((n, 20)) for k in speeds}
    future = person(16)
    t["future_ok"] = (t["loss"] > at + 16) & (t["remaining"] >= at + 16) & (future[:, 5] > 0)
    for key in speeds:
        t["error_" + key] = np.zeros(n)
    for name, ix in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        start = location[ix]
        origin = eye(ally[ix])
        points = origin[:, None] + ray(ally[ix])[:, None] * DIST[None, :, None]
        lead = visibility(scene, cloud, ix, points, origin[:, None])
        initial = visibility(scene, cloud, ix, points, start[:, None]) & lead
        for key, speed in speeds.items():
            path = paths(scene, start, speed[ix])
            visible = visibility(scene, cloud, ix, points, path) & lead
            cos = angular(points, path, heading[ix, None])
            follow = summarize_path(visible, initial[:, 0], cos)
            mask = visible[:, 3]
            align = cos[:, 3]
            span = norm(points - path[:, 3, None])
            endpoint = np.c_[
                mask.mean(1),
                mask[:, :4].mean(1),
                (mask & (align > 0.70)).mean(1),
                (np.exp(5 * (align - 1)) * mask).max(1),
                (np.exp(40 * (align - 1)) * mask).max(1),
                (np.exp(-span / 500) * mask).max(1),
                (mask & ~initial[:, 0]).mean(1),
                (initial[:, 0] & ~mask).mean(1),
            ]
            project[key][ix] = np.c_[endpoint, follow]
            t["error_" + key][ix] = norm(path[:, 1, :2] - eye(future[ix])[:, :2])
        del mesh, scene, tri
    assert gun.shape[1] == 66
    discrepancy = np.max(np.abs(gun[:, 53:61] - project["current"][:, :8]), axis=1)
    print("endpoint delta", int((discrepancy > 1e-4).sum()), float(discrepancy.max()), flush=True)
    assert (discrepancy > 1e-4).sum() < 5
    # Preserve the exact historic Current baseline.
    current = np.c_[gun, project["current"][:, 8:]]
    output = {"current": current}
    for k in ("short", "long", "back", "carry"):
        z = current.copy()
        z[:, BLOCKS["projection"]] = project[k]
        output[k] = z
    output.update(
        coast=np.where(slow[:, None], output["carry"], current),
        brisk=np.where(fast[:, None], output["carry"], current),
        motion=np.c_[current, s0, s1, s1 - s0, cosine, slow, reverse],
    )
    t["carry_projects"] = project["carry"][:, 6] > 0
    return output


def estimate(matrix, truth, group, parts):
    p = np.full_like(truth, np.nan)
    for a, b in parts:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p[te]).all()
        x, z = scale(matrix, tr, te)
        p[te] = expit(z @ logits(x, truth[tr], steps=22))
    assert np.isfinite(p).all()
    return p


def attribution(forms, p, truth, group, parts):
    previous = forms["previous"]
    current = forms["current"]
    width = len(BLOCKS)
    final = (1 << width) - 1
    losses = {0: (p["previous"] - truth) ** 2, final: (p["current"] - truth) ** 2}
    np.testing.assert_array_equal(np.sort(np.concatenate(list(BLOCKS.values()))), np.arange(current.shape[1]))
    for code in range(1, final):
        matrix = previous.copy()
        for j, cols in enumerate(BLOCKS.values()):
            if code & (1 << j):
                matrix[:, cols] = current[:, cols]
        losses[code] = (estimate(matrix, truth, group, parts) - truth) ** 2
    delta = {}
    for j, key in enumerate(BLOCKS):
        effect = np.zeros_like(truth)
        for code in range(final):
            if not code & (1 << j):
                weight = 1 / (width * comb(width - 1, code.bit_count()))
                effect += weight * (losses[code] - losses[code | (1 << j)])
        delta[key] = effect
    np.testing.assert_allclose(sum(delta.values()), losses[0] - losses[final], atol=1e-10)
    return delta


def groups(t):
    r = t["r"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    return dict(
        all=r >= 0,
        first=fst,
        quiet=t["quiet"],
        slow=t["slow"],
        fast=t["fast"],
        other=t["s0"] < 100,
        not_slow=~t["slow"],
        reversal=t["reverse"],
        stop=t["stop"],
        prior_open=t["old_projects"],
        projected=t["projects"],
        lost=t["old_projects"] & ~t["projects"],
        rescued=t["carry_projects"] & ~t["projects"],
        slowing_open=t["old_projects"] & t["slow"],
        t=t["side"] == 0,
        ct=t["side"] == 1,
    )


def summarize(d, t, y, x, age, rows):
    r = t["r"]
    group, cv = folds(d, r)
    truth = np.column_stack([y[k] for k in KEYS]).astype(float)
    fits = {}
    for split, parts in cv.items():
        if split != "strict" and age == 32:
            continue
        p = {}
        for name, matrix in x.items():
            if split != "strict" and name in ("back", "brisk", "short"):
                continue
            p[name] = estimate(matrix, truth, group, parts)
        fits[split] = p
        print(age, split, {k: round(float(((v[:, 0] - truth[:, 0]) ** 2).mean()), 6) for k, v in p.items()}, flush=True)
    if age == 48:
        parts = attribution(x, fits["strict"], truth, group, cv["strict"])
    for scope, m in groups(t).items():
        meta = dict(age=age, scope=scope, n=m.sum(), rounds=len(np.unique(r[m])))
        rows.append(
            dict(
                kind="counts",
                **meta,
                **{k: y[k][m].sum() for k in KEYS},
                slow=t["slow"][m].sum(),
                quiet=t["quiet"][m].sum(),
                prior=t["old_projects"][m].sum(),
                project=t["projects"][m].sum(),
                carry=t["carry_projects"][m].sum(),
                before=t["s0"][m].mean() if m.any() else np.nan,
                now=t["s1"][m].mean() if m.any() else np.nan,
            )
        )
        if m.sum() < 35:
            continue
        ci = bootstrap(d, r[m])
        if age == 48:
            for key, values in parts.items():
                for j, k in enumerate(KEYS):
                    rows.append(
                        dict(
                            kind="shapley",
                            **meta,
                            model=key,
                            target=k,
                            weighted=values[m, j].sum() / len(m),
                            **ci(values[m, j]),
                        )
                    )
        future = m & t["future_ok"]
        if scope in ("all", "slow", "fast", "other", "quiet"):
            ci_position = bootstrap(d, r[future])
            for key in ("carry", "short", "long", "back"):
                dist = t["error_" + key][future]
                base = t["error_current"][future]
                rows.append(
                    dict(
                        kind="distance",
                        scope=scope,
                        age=age,
                        model=key,
                        n=future.sum(),
                        score=dist.mean(),
                        base=base.mean(),
                        **ci_position(base - dist),
                    )
                )
        for split, forecasts in fits.items():
            if split != "strict" and scope not in ("all", "slow", "quiet"):
                continue
            for model, ref in (
                ("coast", "current"),
                ("carry", "current"),
                ("previous", "current"),
                ("short", "current"),
                ("long", "current"),
                ("motion", "current"),
                ("brisk", "current"),
                ("carry", "back"),
            ):
                if model not in forecasts or ref not in forecasts:
                    continue
                if scope not in ("all", "first", "slow", "fast", "quiet", "not_slow") and model not in (
                    "coast",
                    "previous",
                    "carry",
                ):
                    continue
                keep = KEYS if scope in ("all", "quiet", "slow", "fast", "not_slow") else ("line", "fire")
                for k in keep:
                    j = KEYS.index(k)
                    a = forecasts[model][m, j]
                    b = forecasts[ref][m, j]
                    outcome = truth[m, j]
                    loss = (a - outcome) ** 2
                    baseline = (b - outcome) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            **meta,
                            split=split,
                            target=k,
                            model=model,
                            ref=ref,
                            pred=a.mean(),
                            observed=outcome.mean(),
                            hits=outcome.sum(),
                            score=loss.mean(),
                            base=baseline.mean(),
                            weighted=(baseline - loss).sum() / len(m),
                            **ci(baseline - loss),
                        )
                    )
    contrasts(d, t, y, fits["strict"], age, rows)
    alerts(d, t, y, fits["strict"], age, rows)
    return fits


def contrasts(d, t, y, p, age, rows):
    r = t["r"]
    _, code = np.unique(d.series.to_numpy()[r], return_inverse=True)
    size = code.max() + 1
    draws = np.random.default_rng(16315).multinomial(size, np.ones(size) / size, 5000)

    def count(w):
        return draws @ np.bincount(code, w, minlength=size)

    for scope, m in dict(all=r >= 0, quiet=t["quiet"], prior=t["old_projects"]).items():
        a = m & t["slow"]
        b = m & t["fast"]
        if min(a.sum(), b.sum()) < 5:
            continue
        ca = count(a)
        cb = count(b)
        ok = (ca > 0) & (cb > 0)
        for j, k in enumerate(KEYS):
            actual = y[k].astype(float)
            for label, v in dict(raw=actual, residual=actual - p["previous"][:, j]).items():
                gap = (count(v * a)[ok] / ca[ok]) - (count(v * b)[ok] / cb[ok])
                low, high = np.quantile(gap, [0.025, 0.975])
                rows.append(
                    dict(
                        kind="contrast",
                        age=age,
                        scope=scope,
                        target=k,
                        model=label,
                        n=a.sum(),
                        other=b.sum(),
                        score=v[a].mean(),
                        base=v[b].mean(),
                        hits=actual[a].sum(),
                        other_hits=actual[b].sum(),
                        gain=v[a].mean() - v[b].mean(),
                        low=low,
                        high=high,
                    )
                )


def alerts(d, t, y, p, age, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for j, k in enumerate(("line", "fire")):
        for model in ("previous", "current", "coast", "long"):
            q = p[model][:, j]
            for cut in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
                idx = first(r, clock, q, q >= cut)
                if not len(idx):
                    continue
                hits = idx[y[k][idx]]
                lead = (t["line" if j == 0 else "answer"][hits] - t["when"][hits]) / 64
                rows.append(
                    dict(
                        kind="call",
                        age=age,
                        model=model,
                        target=k,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        pred=q[idx].mean(),
                        observed=len(hits) / len(idx),
                        lead=np.median(lead) if len(hits) else np.nan,
                        slow=t["slow"][idx].sum(),
                        **{goal: y[goal][idx].sum() for goal in KEYS},
                    )
                )
    if age != 48:
        return
    move = p["coast"][:, 0] - p["current"][:, 0]
    for label, mask in dict(
        sight=y["line"],
        trade=y["trade"] & y["line"],
        miss=~y["line"],
        late=~y["line"] & (t["line"] < 999),
        fire=y["fire"] & ~y["line"],
    ).items():
        idx = np.flatnonzero(mask & t["slow"] & (p["coast"][:, 0] >= 0.1))
        if not len(idx):
            continue
        a = idx[np.argmax(move[idx])]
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
            {v: round(float(p[v][a, 0]), 4) for v in ("current", "previous", "coast", "long")},
            {
                v: int(t[v][a])
                for v in (
                    "death",
                    "when",
                    "s0",
                    "s1",
                    "projects",
                    "old_projects",
                    "carry_projects",
                    "line",
                    "answer",
                    "foe_loss",
                    "loss",
                )
            },
            {v: int(y[v][a]) for v in KEYS},
            flush=True,
        )


def extend(d, panels, fits, rows):
    ages = tuple(panels)
    r = np.concatenate([panels[a][0]["r"] for a in ages])
    truth = np.column_stack([np.concatenate([panels[a][1][key] for a in ages]) for key in KEYS]).astype(float)
    times = np.concatenate([np.full(len(panels[a][0]["r"]), a) for a in ages])
    group, splits = folds(d, r)
    inputs = {k: np.vstack([panels[a][2][k] for a in ages]) for k in ("current", "previous", "motion")}

    def switch(*names):
        z = inputs["current"].copy()
        for key in names:
            z[:, BLOCKS[key]] = inputs["previous"][:, BLOCKS[key]]
        return z

    inputs["retained"] = switch("projection", "sound")
    inputs["geometry"] = switch("projection")
    inputs["gun"] = switch("sound")
    inputs["blend"] = (inputs["current"] + inputs["previous"]) * 0.5
    for split, cv in splits.items():
        pooled = {}
        for key, z in inputs.items():
            if key in ("gun", "geometry"):
                continue
            pooled[key] = estimate(np.c_[z, times], truth, group, cv)
        for age in ages:
            if age != 48 and (split != "strict" or age == 32):
                continue
            ids = times == age
            y = truth[ids]
            t = panels[age][0]
            np.testing.assert_array_equal(t["r"], r[ids])
            g, plan = folds(d, r[ids])
            p = fits[age][split].copy()
            for key in ("retained", "geometry", "gun", "blend"):
                p[key] = estimate(inputs[key][ids], y, g, plan[split])
            p.update({"pool_" + k: v[ids] for k, v in pooled.items()})
            ci = bootstrap(d, r[ids])
            for model, ref in (
                ("retained", "current"),
                ("gun", "current"),
                ("geometry", "current"),
                ("retained", "previous"),
                ("blend", "current"),
                ("pool_current", "current"),
                ("pool_motion", "current"),
                ("pool_retained", "current"),
                ("pool_blend", "current"),
                ("pool_previous", "previous"),
                ("pool_blend", "previous"),
                ("pool_retained", "previous"),
            ):
                for j, key in enumerate(KEYS):
                    loss = (p[model][:, j] - y[:, j]) ** 2
                    base = (p[ref][:, j] - y[:, j]) ** 2
                    rows.append(
                        dict(
                            kind="memory",
                            age=age,
                            scope="all",
                            split=split,
                            model=model,
                            ref=ref,
                            target=key,
                            n=ids.sum(),
                            score=loss.mean(),
                            base=base.mean(),
                            pred=p[model][:, j].mean(),
                            observed=y[:, j].mean(),
                            **ci(base - loss),
                        )
                    )
            if age == 48 and split == "strict":
                for method in ("pool_current", "pool_blend", "retained"):
                    for target in ("line", "fire"):
                        j = KEYS.index(target)
                        val = p[method][:, j]
                        for cut in (0.1, 0.15, 0.2, 0.3, 0.4):
                            idx = first(t["r"], t["tick"] + t["when"], val, val >= cut)
                            if not len(idx):
                                continue
                            hits = idx[y[idx, j] > 0]
                            delay = (t["line" if target == "line" else "answer"][hits] - t["when"][hits]) / 64
                            rows.append(
                                dict(
                                    kind="call",
                                    age=age,
                                    model=method,
                                    target=target,
                                    cut=cut,
                                    n=len(idx),
                                    rounds=len(np.unique(t["r"])),
                                    hits=len(hits),
                                    miss=len(idx) - len(hits),
                                    pred=val[idx].mean(),
                                    observed=len(hits) / len(idx),
                                    lead=np.median(delay) if len(hits) else np.nan,
                                )
                            )


def main():
    d, panels = prepare()
    rows = []
    fits = {}
    for age, (t, y, x) in panels.items():
        fits[age] = summarize(d, t, y, x, age, rows)
    extend(d, panels, fits, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "age", "target", "model", "ref", "split", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='shapley' and scope in ('all','slow','fast') and target=='line'")[
            ["scope", "model", "gain", "weighted", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
