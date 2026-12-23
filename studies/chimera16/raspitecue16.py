"""Raspite. Does the lateral exit association survive matching?

Development and spectator analysis only. Reproduce Fornacite's
pairs aligned from the view of an opponent who just fired. A fresh
preplant firearm wound starts an eight-tick grid through +56, reset
on each newer wound. Freeze that shooter's two closest living enemies
in horizontal aim, both within ten degrees and visually overlapping
under Carminite's ten-unit width and eye-to-body vertical spans.
Inspect both players' views back to that shooter, accounting for map
geometry, smoke, nominal camera direction and flash. Cover means both
have a screen estimate within ten horizontal degrees. Clear adds a
ten-unit cylinder rejecting teammate intersections on both candidate
rays to the shooter's eye or body. Repeat at radii five and fifteen.
Prior clear additionally requires both already clear eight ticks
earlier. Neither actual awareness nor exact hitboxes are known.

A second, broader check uses the same clock grid and opposition
angle rule when that rival did not discharge in the last eight ticks.
Keep only overlapping pairs already aimed back within ten degrees.
Debounce any such quiet rival with a prior eligible quiet reading
within seven ticks. This check can overlap primary matches and
rounds. Do not treat it as independent confirmation.

Follow the same three players eight ticks. Compare separating beyond
the horizontal width limit via target lateral motion (Exit) to
continued overlap (Hold), requiring an open round with all three
alive. Count deaths, ends and other movement separately. Outcomes
include retaining clear lines, both discharging, counter-damage or
gun kill against that shooter over the following 16 ticks, a double
hit on one discharge or either hit within eight ticks of update,
both surviving through 32 ticks after update or earlier round end,
and pair-side win. One round can contribute several trios. First
uses the earliest reading meeting the initial screen and geometry
rules without inspecting subsequent movement or survival.

Use matched comparisons across distinct rounds. Primary match
covered pairs with exact pair side and both live counts, within
1500 equipment value per surviving player separately on both sides.
Equipment uses current demo inventory value at reading, not starting
cash. In addition require the same initial clear flag, or relax to
exact live-count difference. Average over eligible controls within
each exit then weight supported exits equally. Check stricter
equipment tolerances, other series only, initially clear pairs,
previously clear pairs, and pre-update balance.
Numbers drops inventory tolerances, Difference matches the count
difference instead of both counts, Tight uses 1000 units, Unblocked
adds initial teammate clearance agreement. Probability additionally
matches held pre-move win probabilities to 0.15, Motion matches
projected horizontal gap within half of the combined angular width.
Report available exits, retained exits and controls, and balance.
Intervals are omitted with fewer than five observations per side
or fewer than 4500 draws retaining support. Reported intervals
resample whole series 5000 times, re-establishing supported exits
in each draw. Very small or thinly supported matches do not warrant
precise inference. Estimates condition on survival and observed
actions and cannot identify effects or serve as player instructions.

Projected instead partitions all initially covered pairs by a
fixed threshold on eight-tick extrapolated target lateral motion
alone. This includes deaths, other movement and ends at the update.
Reverse mirrors the same motion for a directional control. Compare
baseline win, survival, reaching measured lateral separation, clear
coverage and Double16 (a two-target hit in either eight-tick window).
Overlap of samples limits comparisons. The missing-control range
for observed win differences assigns every unsupported exit a
control win of one or zero. This measures sensitivity to support,
without claiming a confidence interval or an intervention effect.

Fit ridge-logistic forecasts using all active readings (including
nonoverlap) and the supplementary quiet readings. Base uses earlier
team state, time, equipment and health. Local adds ammo, geometry,
horizontal aiming and motion. Full adds projected displacement.
Use the estimated pre-move round chance as another balance check.
All fits retain Fornacite's team, tournament and map exclusions
(Strict), team and tournament exclusions (Teams) or map exclusion
(Maps). Positive Brier gain means lower error. No held movement
enters initial forecasts. Absolute demo ticks and one-based slots.
Exploratory.
"""

import numpy as np
import pandas as pd
from fornacitecue16 import (
    OUT,
    bearing,
    body,
    bootstrap,
    delta,
    events,
    expit,
    eye,
    first,
    folds,
    line,
    load,
    logits,
    move,
    norm,
    outcomes,
    read,
    sample,
    scale,
    transition,
    views,
    window,
    wrap,
)

FILE = OUT / "raspitecue.csv"


def quiet(b, z):
    off = b["off"]
    ix, h = np.where((off[None, :] >= 0) & (off[None, :] <= 56) & (off[None, :] < b["remaining"][:, None]))
    r = b["r"][ix]
    t = b["tick"][ix] + off[h]
    src = b["r"] * 10**7 + b["tick"]
    keep = src.searchsorted(r * 10**7 + t, side="right") - 1 == ix
    ix, h, r, t = [v[keep] for v in (ix, h, r, t)]
    a, e = window(z["raw"], r, t - 8, 8)
    _, _, i, _, g, k, _ = e.T
    active = np.zeros((len(r), 10), bool)
    fired = (i >= 0) & (g == 1) & (k == 2)
    active[a[fired], i[fired]] = True
    parts = []
    slots = np.arange(10)
    for start in range(0, len(r), 4096):
        sub = slice(start, start + 4096)
        x = b["x"][ix[sub], h[sub]]
        alive = x[:, :, 5] > 0
        vectors = body(x)[:, None, :, :] - eye(x)[:, :, None, :]
        yaw = abs(wrap(bearing(vectors) - x[:, :, None, 3]))
        possible = alive[:, None, :] & (slots[:, None] // 5 != slots[None, :] // 5)
        close = np.where(possible, yaw, 999)
        u, v = np.where(alive & ~active[sub] & ((close <= 10).sum(2) >= 2))
        j, f = np.argsort(close[u, v], axis=1, kind="stable")[:, :2].T
        _, over = line(x[u, v], x[u, j], x[u, f])
        eligible = over & (yaw[u, j, v] <= 10) & (yaw[u, f, v] <= 10)
        parts.append(np.c_[u + start, v, j, f][eligible])
    u, v, j, f = np.concatenate(parts).T
    key = (r[u] * 10 + v) * 10**7 + t[u]
    order = np.argsort(key)
    select = order[np.r_[True, np.diff(key[order]) >= 8]]
    return {name: arr[select] for name, arr in dict(r=r[u], t=t[u], v=v, j=j, f=f, ix=ix[u], h=h[u]).items()}


def prepare(d, z):
    q, x, prev, future, y = sample([], d, z)
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a = np.arange(len(r))
    _, over = line(x[a, v], x[a, j], x[a, f])
    active = {k: q[k][over] for k in ("r", "t", "v", "j", "f", "ix", "h")}
    b = read()
    other = quiet(b, z)
    clip = {k: np.r_[active[k], other[k]] for k in active}
    ix, h = clip["ix"], clip["h"]
    old = b["off"].searchsorted(b["off"][h] - 8)
    np.testing.assert_array_equal(b["off"][old], b["off"][h] - 8)
    frames = [b["x"][ix, p].astype(float) for p in (old, h, h + 1)]
    before, now, next_pose = frames
    r, t, v, j, f = [clip[k] for k in ("r", "t", "v", "j", "f")]
    a = np.arange(len(r))
    clip.update(active=a < over.sum(), ended=z["end"][r] <= t + 8)
    alive = (next_pose[a, v, 5] > 0) & (next_pose[a, j, 5] > 0) & (next_pose[a, f, 5] > 0)
    clip.update(live=alive & ~clip["ended"], loss=~alive & ~clip["ended"])
    initial, later, _, _, _ = views(d, z, clip, now, next_pose)
    lagged = dict(r=r, t=t - 8, v=v, j=j, f=f, live=np.ones(len(r), bool))
    prior, repeat, _, _, _ = views(d, z, lagged, before, now)
    for key in repeat:
        np.testing.assert_array_equal(repeat[key], initial[key])
    after = outcomes(d, z, dict(r=r, t=t + 8, v=v, j=j, f=f))
    before_labels = outcomes(d, z, dict(r=r, t=t, v=v, j=j, f=f))
    targets = dict(
        double16=before_labels["double"] | after["double"],
        win=~before_labels["win"],
        double=after["double"],
        either=after["either"],
        fatal=after["fatal"],
        cover=later["cover"],
        clear=later["clear10"],
    )
    transition(clip, now, next_pose, dict(later))
    assert clip["overlap"].all()
    events(z, clip, targets)
    clip.update(nohit=~before_labels["either"], prior_cover=prior["cover"], prior_clear=prior["clear10"], **initial)
    training = {k: q[k][~over] for k in ("r", "t", "v", "j", "f")}
    training["active"] = np.ones((~over).sum(), bool)
    controls = {k: np.r_[clip[k], training[k]] for k in training}
    return (
        clip,
        targets,
        controls,
        np.concatenate([now, x[~over]]),
        np.concatenate([before, prev[~over]]),
        np.r_[targets["win"], y["win"][~over]],
    )


def refit(d, z, q, x, prev, truth, n, rows, sub):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a = np.arange(len(r))
    assert (truth == (d.win.to_numpy()[r] != j // 5)).all()
    live = x[:, :, 5] > 0
    us = (np.arange(10)[None, :] // 5 == j[:, None] // 5) & live
    them = ~us & live

    def state(mask):
        total = mask.sum(1)
        hp = (mask * x[:, :, 5]).sum(1)
        loadout = (mask * x[:, :, 7]).sum(1)
        mean = loadout / total
        armor = (mask * x[:, :, 6]).sum(1)
        return np.c_[total, hp, mean, armor, loadout, mean < 1500, mean >= 3500]

    side = j // 5
    our, other = state(us), state(them)
    seconds = (t - z["start"][r]) / 64
    base = np.c_[side, our, other, our - other, seconds, t >= z["plant"][r]]
    shooter = x[a, v]
    main = x[a, j]
    mate = x[a, f]
    geometry, _ = line(shooter, main, mate)
    stride = x[:, :, :3] - prev[:, :, :3]

    def actor(k):
        return np.c_[x[a, k, 5:12], x[a, k, 14], norm(stride[a, k])]

    def target(k):
        ray = body(shooter) - eye(x[a, k])
        error = abs(wrap(bearing(ray) - x[a, k, 3]))
        return np.c_[actor(k), np.log1p(norm(ray)), error.clip(max=30), error <= 10, np.exp(-error / 3)]

    local = np.c_[base, q["active"], actor(v), target(j), target(f), geometry]
    proj, _ = line(move(shooter, stride[a, v]), move(main, stride[a, j]), move(mate, stride[a, f]))
    sideway, _ = line(
        shooter, move(main, delta(shooter, main, stride[a, j])[0]), move(mate, delta(shooter, mate, stride[a, f])[0])
    )
    models = dict(base=base, local=local, full=np.c_[local, proj, sideway])
    reverse, _ = line(
        shooter, move(main, -delta(shooter, main, stride[a, j])[0]), move(mate, -delta(shooter, mate, stride[a, f])[0])
    )
    stats = dict(
        reverse=reverse[:, 1],
        side=side,
        us=our[:, 0],
        them=other[:, 0],
        hp=our[:, 1] - other[:, 1],
        gear=our[:, 2],
        rival=other[:, 2],
        time=seconds,
        prior_gap=geometry[:, 1],
        projected=sideway[:, 1],
        pressure=shooter[:, 5],
        motion=(norm(stride[a, j]) + norm(stride[a, f])) / 2,
    )
    group, panel = folds(d, r)
    labels = truth.astype(float)[:, None]
    for split, cv in panel.items():
        forecasts = {}
        for name, matrix in models.items():
            prob = np.full(len(r), np.nan)
            for tr, te in cv:
                train, test = tr[group], te[group]
                assert np.isnan(prob[test]).all() and not (train & test).any()
                left, right = scale(matrix, train, test)
                prob[test] = expit(right @ logits(left, labels[train], steps=14))[:, 0]
            assert np.isfinite(prob).all()
            forecasts[name] = prob
            if split == "strict":
                stats["expected_" + name] = prob
        for scope, subset in dict(
            active=sub["active"],
            quiet=~sub["active"],
            covered=sub["active"] & sub["cover"],
            clear=sub["active"] & sub["clear10"],
        ).items():
            use = np.flatnonzero(subset)
            ci = bootstrap(d, r[use])
            for model, ref in (("local", "base"), ("full", "local"), ("full", "base")):
                p = forecasts[model][use]
                error = (p - truth[use]) ** 2
                old = (forecasts[ref][use] - truth[use]) ** 2
                rows.append(
                    dict(
                        kind="score",
                        scope=scope,
                        split=split,
                        target="win",
                        model=model,
                        ref=ref,
                        n=len(use),
                        score=error.mean(),
                        base=old.mean(),
                        pred=p.mean(),
                        observed=truth[use].mean(),
                        **ci(old - error),
                    )
                )
    return {k: arr[:n] for k, arr in stats.items()}


def sample_masks(q):
    r = q["r"]
    masks = {}

    def earliest(condition):
        return np.isin(np.arange(len(r)), first(r, q["t"], np.zeros(len(r)), condition))

    for label, active in (("active", q["active"]), ("quiet", ~q["active"])):
        conditions = dict(
            covered=q["cover"],
            clear=q["clear10"],
            prior=q["cover"] & q["prior_cover"],
            prior_clear=q["clear10"] & q["prior_clear"],
            blocked=q["cover"] & ~q["clear10"],
        )
        if label == "active":
            conditions.update(
                shared=q["shared"],
                tight=q["tight"],
                clear5=q["clear5"],
                clear15=q["clear15"],
                all=np.ones(len(r), bool),
            )
        for name, condition in conditions.items():
            mask = active & condition
            masks[label + "_" + name] = mask
            if name in ("covered", "clear"):
                masks[label + "_first_" + name] = earliest(mask)
    return masks


def links(d, q, balance, l, r, rule):
    def column(k):
        return balance[k][l, None], balance[k][r]

    def close(k, margin=0):
        a, b = column(k)
        return abs(a - b) <= margin

    ours, theirs = column("us"), column("them")
    count_diff = ours[0] - theirs[0] == ours[1] - theirs[1]
    distinct = q["r"][l, None] != q["r"][r]
    allowed = distinct & close("side")
    if rule == "difference":
        allowed &= count_diff
    else:
        allowed &= close("us") & close("them")
    if rule == "numbers":
        return allowed
    tolerance = 1000 if rule == "tight" else 1500
    allowed &= close("gear", tolerance) & close("rival", tolerance)
    if rule == "unblocked":
        allowed &= q["clear10"][l, None] == q["clear10"][r]
    if rule == "different_series":
        series = d.series.to_numpy()[q["r"]]
        allowed &= series[l, None] != series[r]
    if rule == "probability":
        allowed &= close("expected_full", 0.15)
    if rule == "motion":
        allowed &= close("projected", 0.5)
    return allowed


def contrast(rows, d, q, y, balance, scope, mask, rule):
    l, r = np.flatnonzero(mask & q["away"]), np.flatnonzero(mask & q["remain"])
    exit_wins = y["win"][l].sum()
    report = dict(scope=scope, model=rule, exits=len(l), holds=len(r))
    if not len(l) or not len(r):
        return
    W = np.ones((len(l), len(r)), bool) if rule == "raw" else links(d, q, balance, l, r, rule)
    ix, jx = W.any(1), W.any(0)
    l, r = l[ix], r[jx]
    W = W[ix][:, jx].astype(float)
    report.update(n=len(l), comparison=len(r), links=W.sum())
    if not W.size:
        rows.append(dict(kind="no_support", **report))
        return
    weights = W / W.sum(1, keepdims=True)
    base = weights.mean(0)
    report.update(effective=1 / (base @ base), max_weight=base.max())
    if rule != "raw":
        assert not (q["r"][l, None] == q["r"][r])[W > 0].any()
    if scope in ("active_covered", "active_clear", "quiet_covered", "projected_active_covered") and rule in (
        "raw",
        "numbers",
        "economy",
        "unblocked",
        "probability",
    ):
        for key, values in balance.items():
            rows.append(
                dict(
                    kind="balance",
                    target=key,
                    observed=values[l].mean(),
                    base=base @ values[r],
                    gain=values[l].mean() - base @ values[r],
                    **report,
                )
            )
    # Redraw matched controls with their parent series and recheck support.
    idx = np.r_[l, r]
    groups, levels = pd.factorize(d.series.iloc[q["r"][idx]])
    series = len(levels)
    draws = np.random.default_rng(16).multinomial(series, np.ones(series) / series, size=5000)
    left = draws[:, groups[: len(l)]].astype(float)
    right = draws[:, groups[len(l) :]].astype(float)
    support = right @ W.T
    left *= support > 0
    denom = left.sum(1)
    right *= (left / support.clip(min=1)) @ W
    valid = denom > 0
    assert np.allclose(right.sum(1), denom)
    use_interval = len(l) >= 5 and len(r) >= 5 and valid.sum() >= 4500
    report.update(series=series, draws=valid.sum())
    for key, value in y.items():
        if rule not in ("raw", "economy", "unblocked") and key not in ("win", "double", "safe", "residual"):
            continue
        values = value.astype(float)
        left_mean = values[l].mean()
        right_mean = base @ values[r]
        if use_interval:
            delta = (left @ values[l] - right @ values[r])[valid] / denom[valid]
            lo, hi = np.quantile(delta, [0.025, 0.975])
        else:
            lo, hi = np.nan, np.nan
        bounds = {}
        if key == "win":
            count = report["exits"]
            high_bound = (exit_wins - right_mean * len(l)) / count
            bounds = dict(support_low=high_bound - (count - len(l)) / count, support_high=high_bound)
        rows.append(
            dict(
                kind="contrast",
                **bounds,
                target=key,
                observed=left_mean,
                base=right_mean,
                gain=left_mean - right_mean,
                low=lo,
                high=hi,
                **report,
            )
        )


def direction(rows, d, q, y, balance, masks):
    for key in ("projected", "reverse"):
        move = balance[key] > 1
        candidates = dict(q, away=move, remain=~move)
        targets = dict(
            win=y["win"],
            safe=y["safe"],
            clear=y["clear"],
            exit=q["away"],
            death=q["loss"],
            double16=y["double16"],
            reply=y["reply"],
            residual=y["residual"],
        )
        for name in ("active_covered", "active_first_covered", "quiet_covered", "active_clear"):
            subset = masks[name]
            if key == "reverse" and name != "active_covered":
                continue
            for rule in ("raw", "economy"):
                contrast(rows, d, candidates, targets, balance, key + "_" + name, subset, rule)


def examples(d, q, y, balance, m):
    mask = m["active_covered"]
    l, r = np.flatnonzero(mask & q["away"]), np.flatnonzero(mask & q["remain"])
    allowed = links(d, q, balance, l, r, "unblocked")
    a, b = np.where(allowed)
    if not len(a):
        return
    gap = abs(balance["expected_full"][l[a]] - balance["expected_full"][r[b]])
    for name, good in dict(nearest=np.ones(len(a), bool), failure=~y["win"][l[a]]).items():
        ix = np.flatnonzero(good)
        if not len(ix):
            continue
        k = ix[gap[ix].argmin()]
        for role, i in (("exit", l[a[k]]), ("hold", r[b[k]])):
            game = d.iloc[q["r"][i]]
            print(
                name,
                role,
                game.pair,
                game.series,
                game["map"],
                game["round"],
                q["t"][i],
                "CT" if q["j"][i] >= 5 else "T",
                q["j"][i] % 5 + 1,
                q["f"][i] % 5 + 1,
                "enemy",
                q["v"][i] % 5 + 1,
                {key: round(balance[key][i].item(), 3) for key in ("us", "them", "gear", "rival", "expected_full")},
                {key: int(y[key][i]) for key in ("double", "reply", "finish", "safe", "win")},
                flush=True,
            )


def main():
    d, z = load()
    q, outcomes, controls, current, old, truth = prepare(d, z)
    rows = []
    n = len(q["r"])
    print("overlaps", n, q["active"].sum(), flush=True)
    balance = refit(d, z, controls, current, old, truth, n, rows, q)
    balance.update(initial_clear=q["clear10"].astype(float), initial_cover=q["cover"].astype(float))
    y = {
        name: outcomes[name]
        for name in ("win", "safe", "double", "either", "clear", "cover", "reply", "finish", "two_fire")
    }
    y["residual"] = y["win"] - balance["expected_full"]
    masks = sample_masks(q)
    for scope, mask in masks.items():
        for label in ("away", "remain", "other", "loss", "ended"):
            case = q[label] & mask
            rows.append(
                dict(
                    kind="counts",
                    scope=scope,
                    model=label,
                    n=case.sum(),
                    rounds=len(np.unique(q["r"][case])),
                    **{key: v[case].sum() for key, v in y.items() if key != "residual"},
                )
            )
        if scope == "active_all":
            continue
        rules = ["raw", "economy"]
        if scope in ("active_covered", "active_clear", "active_first_covered", "quiet_covered"):
            rules.extend(["numbers", "difference", "different_series", "probability", "unblocked", "tight", "motion"])
        for rule in rules:
            contrast(rows, d, q, y, balance, scope, mask, rule)
    direction(rows, d, q, dict(y, double16=outcomes["double16"]), balance, masks)
    examples(d, q, y, balance, masks)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
