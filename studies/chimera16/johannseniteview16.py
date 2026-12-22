"""Johannsenite. Which teammate shots follow through on a wound source?

Development only. Restrict Petedunnite to fresh preplant gun wounds
in Refugegrid with one unambiguous source. Require both the injured
player and at least one teammate to be alive at the reading as well
as an opponent and an active round. Select the living teammate with
the most recent firearm discharge strictly after injury through +16
ticks. Break simultaneous shot ties by lowest slot. Repeat at +8 ticks.
Fit one row per such wound. Do not require the attacker to survive.
Include the most recent kill and trade flags from Petedunnite.

The primary target is a subsequent positive gun injury by this teammate
to the source between reading and +64 ticks from the wound. Also score
a gun kill of the source, damage to any rival, another teammate's hit
on the source, survival of each friendly and win. No action and early
round ends count as no hit. Before requires a hit strictly before death of the wounded player.
Late requires one strictly after that death. A same-tick hit is neither.
Joint requires a hit and the wounded player surviving through +64. We
also stack inner cross-fitted action probabilities on the direct win
model with four inner series groups. Timing adds Before, Late and kill.
Survival adds survival of each friendly. Full includes both sets.

Friendly forecasts do not receive attacker identity or hidden enemy
state. Anonymous screens require the estimated scope-adjusted camera,
no ongoing flash and clear smoke and static ray proxies. Center is
the angular error to the nearer of chest or head of any estimated
onscreen rival. Compare earlier heading, a displaced heading and the
wounded player's centering. Floor uses the latest pose at or before
the selected shot, up to seven ticks stale. Projection asks if the
teammate's gaze aligns with an approximate friendly report from the
wounded player's screen. Use the injury-time bearing for Project. Refresh adds a second
projection from the wounded player's current screen. Shifted rotates
that new projection as a check. No actual communication is assumed.
Contrast rows compare raw rates. Adjusted rows compare residuals from
held forecasts using the action-only model. Neither establishes causation.

Spectator-only groups use the actual wound source for replay diagnosis,
including whether an estimated center within five degrees covered that
rival. No such assignment enters friendly predictions. An early hit
means damage to that source by this teammate after wound through reading.
Clean excludes any early hit by this teammate on that rival and requires
the source still alive at reading. These are scoring subsets only.

The primary contrast adds current anonymous centering to action and
screen controls at +16. Strict excludes both teams, event and map.
Teams permits map. Maps excludes map alone. Positive gain is reference
minus new Brier. Intervals are paired series resamples with 5,000 draws
and fixed forecasts. Calls keep one earliest qualifying case per round
and highest score on ties, lead is median seconds on hits. Replays list
absolute tick and one-based slots. Hypotheses are exploratory, timings
are observational and the two landmarks overlap. No causal advice.
"""

import numpy as np
import pandas as pd
from kosmochlorview16 import camera, direction, reports
from omphaciteview16 import logits, norm, scale, sight, wrap
from petedunniteview16 import OUT, assemble, bootstrap, first, fit, folds, index, load, window
from refugegrid16 import read
from scipy.special import expit

FILE = OUT / "johannseniteview.csv"


def link(z, b):
    q = index(z)

    def key(r, tick, i):
        return (r * 10 + i) * 10**7 + tick

    source = key(q["r"], q["tick"], q["i"])
    target = key(b["r"], b["tick"], b["j"])
    ids = np.searchsorted(source, target)
    np.testing.assert_array_equal(source[ids], target)
    assert not q["multi"][ids].any()
    np.testing.assert_array_equal(q["source"][ids], b["i"])
    out = {k: v[ids] for k, v in q.items()}
    out["ix"] = np.arange(len(ids))
    return out


def selected(d, z, b, q, delay, rows):
    t, y, features, masks = assemble(d, z, q, delay, rows)
    use = masks["after"]
    t = {k: v[use] for k, v in t.items()}
    base = features["both"][use]
    r, i, now, tick, source = [t[k] for k in ("r", "i", "now", "tick", "source")]
    n = len(i)
    w = np.arange(n)
    a, e = window(z["raw"], r, tick - 32, 96)
    _, at, s, v, gun, kind, hp = e.T
    lag = at - tick[a]
    valid = (s >= 0) & (gun == 1)
    ally = valid & (s != i[a]) & (s // 5 == i[a] // 5)
    shot = ally & (kind == 2)
    post = (lag > 0) & (lag <= delay)
    latest = np.full((n, 10), -1)
    flag = shot & post
    np.maximum.at(latest, (a[flag], s[flag]), lag[flag])
    latest[z["fall"][r] <= now[:, None]] = -1
    j = latest.argmax(1)
    moment = latest[w, j]
    assert (moment > 0).all()
    mine = s == j[a]
    rival = (v >= 0) & (v // 5 != s // 5)
    wound = mine & rival & (gun == 1) & (kind == 0) & (hp > 0)
    kill = mine & rival & (gun == 1) & (kind == 1)
    assigned = v == source[a]
    future = lag > delay

    def count(flag):
        return np.bincount(a[flag], minlength=n)

    def onset(flag):
        times = np.full(n, 999)
        np.minimum.at(times, a[flag], lag[flag] - delay)
        return times

    current = count(mine & shot & post)
    prior = count(mine & shot & (lag <= 0))
    hit = onset(wound & assigned & future)
    pay = onset(kill & assigned & future)
    early = count(wound & assigned & post) > 0
    clear = z["fall"][r, source] > now
    other = count(ally & ~mine & assigned & (kind == 0) & (hp > 0) & future) > 0
    targets = dict(
        hit=hit < 999,
        pay=pay < 999,
        damage=count(wound & future) > 0,
        other=other,
        survive=y["survive"][use],
        safe=z["fall"][r, j] > tick + 64,
        win=y["win"][use],
    )
    loss = t["loss"]
    targets.update(
        before=(hit < 999) & (hit < loss),
        late=(hit < 999) & (hit > loss),
        joint=(hit < 999) & targets["survive"],
        tie=(hit < 999) & (hit == loss),
    )
    assert not ((hit < 999) & ~(targets["before"] | targets["late"] | targets["tie"])).any()
    np.testing.assert_array_equal(y["support"][use], (hit < 999) | other)
    t.update(actor=j, current=current, prior_shots=prior, hit_at=hit, pay_at=pay, early=early, clear=clear, shot=moment)
    print("selected", delay, n, "shots", current.sum(), "clean", (clear & ~early).sum(), flush=True)
    return t, targets, base


def poses(d, z, b, t, delay):
    r = t["r"]
    ix = t["ix"]
    times = np.arange(0, delay + 1, 8)
    slots = np.searchsorted(b["off"], times)
    np.testing.assert_array_equal(times, b["off"][slots])
    x = b["x"][ix[:, None], slots]
    raw = x.reshape(-1, 10, x.shape[-1])
    clock = t["tick"][:, None] + times
    meta = d.iloc[np.repeat(r, len(times))].reset_index(drop=True)
    meta["seconds"] = ((clock - z["start"][r, None]) / 64).ravel()
    live = raw[:, :, 5] > 0
    expected = z["fall"][r, None, :] > clock[:, :, None]
    np.testing.assert_array_equal(live.reshape(expected.shape), expected)
    seen = camera(raw, sight(dict(cur=raw, live=live, frame=meta)))
    return x, seen.reshape(len(x), len(times), 10, 10)


def angular(x, screen, viewer, angles):
    """Error to any centered screen subject. Return per-rival for scoring only."""
    w = np.arange(len(viewer))
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    f = direction(angles[:, 0], -angles[:, 1])

    def distance(point):
        diff = point - eye[w, viewer, None]
        cosine = np.sum(diff * f[:, None], axis=2) / norm(diff).clip(min=1)
        return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))

    return np.where(screen[w, viewer], np.minimum(distance(eye), distance(chest)), 180.0)


def projected(old, screen, cur, i, j):
    """Anonymous five-degree injury-time report and current friendly gaze."""
    w = np.arange(len(i))
    allowed = np.arange(10)[None, :] == i[:, None]
    eye, a, e = reports(old, screen, allowed)
    ranges = np.array([128, 192, 256, 384, 512, 768, 1024, 1536, 2048])
    points = eye[w, i, None] + direction(a, e)[w, i, None] * ranges[None, :, None]
    actor = cur[w, j]
    origin = actor[:, :3].copy()
    origin[:, 2] += 64 - 18 * actor[:, 11]
    dx = points - origin[:, None]
    dist = norm(dx)
    valid = screen[w, i].any(1)[:, None] & (dist >= 64) & (dist <= 3072)

    def error(change):
        f = direction(actor[:, 3] + change, -actor[:, 4])
        cos = (dx * f[:, None]).sum(2) / dist.clip(min=1)
        return np.rad2deg(np.arccos(np.where(valid, cos, -1).max(1).clip(-1, 1)))

    return error(0), error(np.random.default_rng(16).choice([-45, 45], len(i)))


def design(t, base, x, seen):
    i, j, src = t["i"], t["actor"], t["source"]
    w = np.arange(len(i))
    old, cur = x[:, 0], x[:, -1]
    prior, view = seen[:, 0], seen[:, -1]
    at = t["shot"] // 8
    floor = x[w, at]
    shot_view = seen[w, at]
    here = cur[w, j]
    prev = old[w, j]
    current = angular(cur, view, j, here[:, 3:5])
    past = angular(old, prior, j, prev[:, 3:5])
    moment = angular(floor, shot_view, j, floor[w, j, 3:5])
    stale = angular(cur, view, j, prev[:, 3:5])
    offset = here[:, 3:5].copy()
    offset[:, 0] += np.random.default_rng(16).choice([-20, 20], len(i))
    rotated = angular(cur, view, j, offset)
    wrong = angular(cur, view, i, cur[w, i, 3:5])
    error = current.min(1)
    centered = error <= 5
    source_error = current[w, src]
    correct = source_error <= 5
    prior_correct = past[w, src] <= 5
    visible = view[w, j].any(1)
    witness = prior[w, i].any(1)
    project, displaced = projected(old, prior, cur, i, j)
    old_project, _ = projected(old, prior, old, i, j)
    recent_project, shifted = projected(cur, view, cur, i, j)
    old_link = (old_project <= 8) & (past.min(1) <= 5)
    recent = project <= 8
    linked = recent & centered
    clean = t["clear"] & ~t["early"]
    speed = norm(here[:, :2] - prev[:, :2]) * 64 / (t["now"] - t["tick"])
    turn = abs(wrap(here[:, 3] - prev[:, 3]))
    act = np.c_[
        base,
        t["current"],
        t["prior_shots"],
        t["prior_shots"] == 0,
        t["shot"],
        here[:, 5:11],
        here[:, 14] > 0,
        speed,
        turn.clip(max=80),
        norm(cur[w, i, :3] - here[:, :3]).clip(max=2000),
    ]
    screens = np.c_[
        act, visible, view[w, j].sum(1), witness, view[w, i].any(1), prior[w, j].any(1), shot_view[w, j].any(1)
    ]

    def focus(err):
        return np.c_[err <= 2, err <= 5, np.maximum(0, 1 - err / 20)]

    aim = np.c_[screens, focus(error)]

    def align(angle):
        return np.c_[aim, angle <= 8, (angle <= 8) & centered, np.maximum(0, 1 - angle / 20)]

    designs = dict(
        base=act,
        screens=screens,
        aim=aim,
        prior=np.c_[screens, focus(past.min(1))],
        floor=np.c_[screens, focus(moment.min(1))],
        stale=np.c_[screens, focus(stale.min(1))],
        wrong=np.c_[screens, focus(wrong.min(1))],
        rotate=np.c_[screens, focus(rotated.min(1))],
        project=align(project),
        displaced=align(displaced),
        history=np.c_[align(project), old_link, old_link & linked, linked & ~old_link],
    )
    for key, angle in (("refresh", recent_project), ("shifted", shifted)):
        designs[key] = np.c_[designs["project"], angle <= 8, (angle <= 8) & centered, np.maximum(0, 1 - angle / 20)]
    order = np.lexsort((i, t["now"], t["r"]))
    take = order[np.unique(t["r"][order], return_index=True)[1]]
    fresh = t["prior_shots"] == 0
    masks = dict(
        all=w >= 0,
        once=np.isin(w, take),
        seen=visible,
        none=~visible,
        fresh=fresh,
        busy=~fresh,
        afterkill=t["linked"],
        trade=t["trade"],
        clean=clean,
        active=t["clear"],
        early=t["early"],
        source_dead=~t["clear"],
        t=i < 5,
        ct=i >= 5,
        report=witness,
        no_report=~witness,
        center=centered,
        aligned=linked,
        disagree=centered & witness & ~recent,
        unknown=centered & ~witness,
        exact=correct,
        elsewhere=centered & ~correct,
        offcenter=(source_error < 180) & ~correct,
        other_contact=visible & (source_error >= 180),
        source_now=source_error < 180,
        held=correct & prior_correct,
        acquired=correct & ~prior_correct,
        lost=~correct & prior_correct,
        at_shot=moment[w, src] <= 5,
        no_kill=~t["kills"],
        no_early=~t["immediate"],
    )
    masks.update(new=linked & ~old_link, held_report=linked & old_link)
    for key in ("exact", "elsewhere", "aligned", "disagree", "unknown", "offcenter", "held", "acquired"):
        masks["clean_" + key] = clean & masks[key]
    t.update(
        angle=error,
        projection=project,
        centered=centered,
        source_center=correct,
        at_shot=moment[w, src] <= 5,
        aligned=linked,
        witness=witness,
    )
    assert all(np.isfinite(v).all() for v in designs.values())
    return designs, masks


def calls(rows, d, t, y, m, p, delay):
    r = t["r"]
    for model in ("screens", "aim", "project"):
        q = p[model][:, 0]
        for cut in (0.20, 0.35, 0.50, 0.65):
            idx = first(r, t["now"], q, q >= cut)
            if not len(idx):
                continue
            hit = idx[y["hit"][idx]]
            rows.append(
                dict(
                    kind="call",
                    scope="all",
                    split="strict",
                    delay=delay,
                    model=model,
                    target="hit",
                    n=len(idx),
                    rounds=len(np.unique(r)),
                    cut=cut,
                    hits=len(hit),
                    miss=len(idx) - len(hit),
                    pred=q[idx].mean(),
                    observed=len(hit) / len(idx),
                    lead=np.median(t["hit_at"][hit]) / 64 if len(hit) else np.nan,
                    pay=y["pay"][idx].sum(),
                    survive=y["survive"][idx].sum(),
                    win=y["win"][idx].sum(),
                )
            )
            if model != "project" or cut != 0.35 or delay != 16:
                continue
            for label, condition in dict(hit=y["hit"], miss=~y["hit"], joint=y["joint"] & y["pay"]).items():
                pool = idx[condition[idx] & m["clean"][idx]]
                if not len(pool):
                    continue
                k = pool[np.argmax(q[pool])]
                example = d.iloc[r[k]]
                print(
                    "replay",
                    label,
                    example.pair,
                    example["map"],
                    example["round"],
                    int(t["now"][k]),
                    "CT" if t["i"][k] >= 5 else "T",
                    "wounded",
                    int(t["i"][k] % 5 + 1),
                    "actor",
                    int(t["actor"][k] % 5 + 1),
                    {name: round(float(p[name][k, 0]), 4) for name in ("base", "screens", "aim", "project", "refresh")},
                    {
                        name: round(float(t[name][k]), 2)
                        for name in ("angle", "projection", "source_center", "hit_at", "pay_at")
                    },
                    {name: int(val[k]) for name, val in y.items()},
                    flush=True,
                )


def evaluate(rows, d, t, y, truth, masks, p, delay, split):
    if split == "strict":
        contrasts(rows, d, t, y, masks, delay, p["base"])
        calls(rows, d, t, y, masks, p, delay)
    err = {k: (v - truth) ** 2 for k, v in p.items()}
    print("score", delay, split, {k: round(float(v[:, 0].mean()), 5) for k, v in err.items()}, flush=True)
    tests = (
        ("screens", "base"),
        ("aim", "screens"),
        ("aim", "base"),
        ("aim", "prior"),
        ("aim", "stale"),
        ("aim", "wrong"),
        ("aim", "rotate"),
        ("aim", "floor"),
        ("project", "aim"),
        ("refresh", "project"),
        ("refresh", "shifted"),
        ("project", "displaced"),
        ("history", "project"),
        ("project", "base"),
    )
    for scope, m in masks.items():
        if not m.any():
            continue
        r = t["r"][m]
        meta = dict(scope=scope, split=split, delay=delay, rounds=len(np.unique(r)), n=len(r))
        ci = bootstrap(d, r)
        if split == "strict":
            hit = m & y["hit"]
            rows.append(
                dict(
                    kind="groups",
                    **meta,
                    **{k: v[m].sum() for k, v in y.items()},
                    early=t["early"][m].sum(),
                    live=t["clear"][m].sum(),
                    source_center=t["source_center"][m].sum(),
                    aligned=t["aligned"][m].sum(),
                    centered=t["centered"][m].sum(),
                    witness=t["witness"][m].sum(),
                    lead=np.median(t["hit_at"][hit]) / 64 if hit.any() else np.nan,
                )
            )
            for col, key in ((0, "hit"), (4, "survive"), (6, "win")):
                q = p["project"][m, col]
                z = y[key][m]
                rows.append(
                    dict(
                        kind="residual",
                        **meta,
                        model="project",
                        target=key,
                        pred=q.mean(),
                        observed=z.mean(),
                        **ci(z - q),
                    )
                )
        if scope not in (
            "all",
            "once",
            "clean",
            "active",
            "fresh",
            "busy",
            "report",
            "no_report",
            "no_kill",
            "t",
            "ct",
            "afterkill",
            "seen",
            "center",
        ):
            continue
        if split != "strict" and scope not in ("all", "clean"):
            continue
        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if scope not in ("all", "clean") and (model, ref) not in (("aim", "screens"), ("project", "aim")):
                continue
            for j, key in enumerate(y):
                if scope not in ("all", "clean") and key not in ("hit", "survive", "win"):
                    continue
                if key == "tie" or (model == "history" and key not in ("hit", "pay", "survive", "win")):
                    continue
                if ref in ("prior", "wrong", "stale", "rotate", "floor", "displaced") and key not in ("hit", "pay"):
                    continue
                loss = err[model][m, j]
                base = err[ref][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        model=model,
                        ref=ref,
                        target=key,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=p[model][m, j].mean(),
                        observed=truth[m, j].mean(),
                        **ci(base - loss),
                    )
                )


def contrasts(rows, d, t, y, masks, delay, forecast):
    """Series differences in conditional event proportions, for diagnostics."""
    for a, b in (
        ("clean_exact", "clean_elsewhere"),
        ("clean_acquired", "clean_held"),
        ("clean_aligned", "clean_disagree"),
        ("new", "held_report"),
    ):
        use = masks[a] | masks[b]
        if not masks[a].any() or not masks[b].any():
            continue
        code, levels = pd.factorize(d.series.iloc[t["r"][use]])
        count = len(levels)
        draw = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)

        def mean(mask, value, code=code, draw=draw):
            mass = np.bincount(code, mask)
            total = np.bincount(code, mask * value)
            denominator = draw @ mass
            return total.sum() / mass.sum(), (draw @ total) / np.where(denominator > 0, denominator, np.nan)

        for name in ("hit", "damage", "survive", "before", "late", "joint", "win"):
            first_value, u = mean(masks[a][use], y[name][use])
            second_value, v = mean(masks[b][use], y[name][use])
            lo, hi = np.nanquantile(u - v, [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast",
                    scope=a,
                    ref=b,
                    delay=delay,
                    n=masks[a].sum(),
                    comparison=masks[b].sum(),
                    target=name,
                    observed=first_value,
                    base=second_value,
                    gain=first_value - second_value,
                    low=lo,
                    high=hi,
                    series=count,
                )
            )
            adj = y[name][use] - forecast[use, list(y).index(name)]
            first_value, u = mean(masks[a][use], adj)
            second_value, v = mean(masks[b][use], adj)
            lo, hi = np.nanquantile(u - v, [0.025, 0.975])
            rows.append(
                dict(
                    kind="adjusted",
                    scope=a,
                    ref=b,
                    delay=delay,
                    n=masks[a].sum(),
                    comparison=masks[b].sum(),
                    target=name,
                    observed=first_value,
                    base=second_value,
                    gain=first_value - second_value,
                    low=lo,
                    high=hi,
                    series=count,
                )
            )


def stack(d, t, y, x, p, masks, group, cv, rows, delay):
    """Use held action probabilities to assess transfer to round forecasts."""
    series = pd.factorize(d.series.iloc[t["r"]])[0] % 4
    keys = ("before", "late", "pay", "survive", "safe")
    columns = [list(y).index(k) for k in keys]
    actions = np.column_stack([y[k] for k in keys]).astype(float)
    target = y["win"].astype(float)[:, None]
    designs = dict(timing=[0, 1, 2], survival=[3, 4], full=[0, 1, 2, 3, 4])
    forecasts = {key: np.full(len(target), np.nan) for key in designs}
    for a, b in cv:
        tr, te = a[group], b[group]
        mid = np.zeros_like(actions)
        mid[te] = p[te][:, columns]
        for s in np.unique(series[tr]):
            train = tr & (series != s)
            hold = tr & (series == s)
            left, right = scale(x, train, hold)
            mid[hold] = expit(right @ logits(left, actions[train], steps=14))
        for name, ix in designs.items():
            left, right = scale(np.c_[x, mid[:, ix]], tr, te)
            forecasts[name][te] = expit(right @ logits(left, target[tr], steps=14)).ravel()
    forecasts["project"] = p[:, list(y).index("win")]
    for scope in ("all", "once", "clean", "center"):
        m = masks[scope]
        ci = bootstrap(d, t["r"][m])
        for model, ref in (("timing", "project"), ("survival", "project"), ("full", "project"), ("full", "survival")):
            old = (forecasts[ref][m] - target[m, 0]) ** 2
            loss = (forecasts[model][m] - target[m, 0]) ** 2
            rows.append(
                dict(
                    kind="stage",
                    split="strict",
                    delay=delay,
                    scope=scope,
                    n=m.sum(),
                    model=model,
                    ref=ref,
                    target="win",
                    score=loss.mean(),
                    base=old.mean(),
                    pred=forecasts[model][m].mean(),
                    observed=target[m].mean(),
                    **ci(old - loss),
                )
            )


def main():
    d, z = load()
    b = read()
    q = link(z, b)
    rows = []
    for delay in (16, 8):
        t, y, base = selected(d, z, b, q, delay, rows)
        x, seen = poses(d, z, b, t, delay)
        designs, masks = design(t, base, x, seen)
        truth = np.column_stack(list(y.values())).astype(float)
        group, plan = folds(d, t["r"])
        for split, cv in plan.items():
            v = {
                k: a
                for k, a in designs.items()
                if split == "strict" or k in ("base", "screens", "aim", "project", "refresh")
            }
            p = fit(v, truth, group, cv)
            evaluate(rows, d, t, y, truth, masks, p, delay, split)
            if split == "strict":
                stack(d, t, y, designs["project"], p["project"], masks, group, cv, rows, delay)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
