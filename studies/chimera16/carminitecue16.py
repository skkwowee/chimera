"""Carminite. Can breaking a line precede a safer discharge?

Development spectator analysis. Refresh every eight ticks from a
Refuge preplant gun wound through +64 ticks. The most recent wound
resets the grid, highest index for simultaneous wounds. Wounds are
unambiguous first positive opposing gun damage to a victim after
64 ticks free of such damage. Require no future action or damage.
At an open reading keep each living player who fired in the last
eight ticks including now. Select two living opponents closest to
the current horizontal crosshair, both within ten degrees. Repeated
windows for one shooter could cover the same future tick after a
grid reset. Drop any with an earlier eligible reading for that
shooter in the last seven ticks. Use the prior eight-tick pose for
the same three players. This is a local sample during active fights.

Score either or both opponents taking damage from this shooter on a
firearm discharge during the next eight ticks. Double requires both
named targets on one discharge tick. Also record any gun kill of the
pair and round win for the shooter's side. Clean excludes shooter
gun damage to either candidate in the reading and preceding 32 ticks.
Untouched excludes gun damage to either from any enemy in that span.
A wound somewhere in the round is still required to start the grid.
Neither group guarantees a combat-free round. First takes the earliest
qualifying shooter in a round with stable ties. No opponent identity
from a future hit enters features or pair selection.

A line overlaps when torso-to-eye vertical intervals intersect and
the horizontal separation of the targets from this shooter is no
larger than the sum of two angular radii for a ten-unit half width.
A break compares that same trio eight ticks ago and now, never
dropping deaths during the prediction window. Break results condition
on both candidates still living and close in yaw at the reading.
Repeat with no shooter damage to the pair, also after controlling
for rough aim and movement via held forecasts. Compare with a
geometric projection in which only the targets moved, or only
the shooter moved. A distinct earlier landmark freezes the original
targets at a reading with current overlap, follows them for eight
ticks and explicitly counts deaths or round ends. Later outcomes
never enter the earlier forecasts. This follow-up uses readings
through +56 to keep the +8 check on the same sampling grid. Exclude
players who died or rounds closing by the second reading from
post-update comparisons and report their number. Score the original
pair at +9 through +16 without requiring continued fire.

A separate retrospective check selects the future damaging discharge,
shooter and lowest-slot fresh victim. Count earlier overlaps with any
living opponent on that victim's side and check whether the actual
second victim matched. First_hit requires no previous positive opposing
gun injury in the entire round. Prebreak compares losing all overlap
while retaining a living candidate against continued overlap with an
original candidate. Exclude lost or replaced candidates. Selection
requires the future shot to land and identifies a future victim, so
these are replay observations and must never be treated as forecasts.

Base uses current health, status, equipment, prior injury, gunfire,
movement, estimated line of sight, player counts, range and rough
centering. Add explicit pair separation and vertical overlap (Line),
stale or perturbed geometry, past-to-current changes (Change), and
six ticks of projected movement (Project). Reverse negates projection.
Stage multiplies estimated damage probability by conditional Double
learned solely on training hits. No engine hitbox, bullet trajectory,
true perception or intent is identified. No player advice and no
causal interpretation. Models are ridge logistic. Strict excludes
both teams, tournament and map. Teams allows map, Maps excludes only
map. Fixed forecasts with 5000 whole-series paired bootstrap draws.
First call in a round, highest score on ties, seconds of lead on
correct calls at 64 Hz. Absolute replay ticks and one-based team
slots. Main comparison Line versus Base for Double. Exploratory.
"""

import numpy as np
import pandas as pd
from pyromorphiteview16 import screen
from scipy.special import expit
from wulfeniteview16 import (
    OUT,
    bearing,
    body,
    bootstrap,
    eye,
    first,
    folds,
    load,
    logits,
    norm,
    read,
    scale,
    window,
    wrap,
)

FILE = OUT / "carminitecue.csv"


def clocks(rows, b, z):
    off = b["off"]
    ix, h = np.where((off[None, :] >= 0) & (off[None, :] <= 64) & (off[None, :] < b["remaining"][:, None]))
    r = b["r"][ix]
    t = b["tick"][ix] + off[h]
    src = b["r"] * 10**7 + b["tick"]
    assert (np.diff(src) >= 0).all()
    keep = src.searchsorted(r * 10**7 + t, side="right") - 1 == ix
    ix, h, r, t = [v[keep] for v in (ix, h, r, t)]
    assert (t < z["end"][r]).all()
    a, e = window(z["raw"], r, t - 8, 8)
    _, at, i, _, g, k, _ = e.T
    active = np.zeros((len(r), 10), bool)
    sel = (i >= 0) & (g == 1) & (k == 2)
    active[a[sel], i[sel]] = True
    u, v = np.where(active & (b["x"][ix, h, :, 5] > 0))
    ix, h, r, t = [value[u] for value in (ix, h, r, t)]
    x = b["x"][ix, h].astype(float)
    a = np.arange(len(r))
    alive = (x[:, :, 5] > 0) & (np.arange(10)[None, :] // 5 != v[:, None] // 5)
    yaw = abs(wrap(bearing(body(x) - eye(x[a, v])[:, None, :]) - x[a, v, 3, None]))
    close = np.where(alive, yaw, 999)
    j, f = np.argsort(close, axis=1, kind="stable")[:, :2].T
    eligible = close[a, f] <= 10
    order = np.flatnonzero(eligible)
    key = ((r * 10 + v) * 10**7 + t)[order]
    order = order[np.argsort(key)]
    keep = np.r_[True, np.diff(np.sort(key)) >= 8]
    idx = order[keep]
    rows.append(dict(kind="selection", scope="active", n=len(v), close=eligible.sum(), retained=len(idx)))
    ix, h, r, t, v, j, f, x = [arr[idx] for arr in (ix, h, r, t, v, j, f, x)]
    old = off.searchsorted(off[h] - 8)
    np.testing.assert_array_equal(off[old], off[h] - 8)
    prev = b["x"][ix, old].astype(float)
    assert ((x[:, :, 5] > 0) <= (prev[:, :, 5] > 0)).all()
    return dict(r=r, t=t, v=v, j=j, f=f, ix=ix, h=h), x, prev


def outcomes(d, z, q):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a, e = window(z["raw"], r, t - 33, 41)
    _, at, i, b, g, k, hp = e.T
    dt = at - t[a]
    past = dt <= 0
    fired = (g == 1) & (k == 2) & (i == v[a])
    hit = (g == 1) & (k == 0) & (i >= 0) & (b >= 0) & (i // 5 != b // 5) & (hp > 0)
    same = hit & (i == v[a])
    pair = (b == j[a]) | (b == f[a])

    def count(mask):
        return np.bincount(a[mask], minlength=len(r))

    def age(mask):
        out = np.full(len(r), 40)
        mask = mask & past
        np.minimum.at(out, a[mask], -dt[mask])
        return out

    q.update(
        clean=count(same & pair & past) == 0,
        untouched=count(hit & pair & past) == 0,
        gap=age(fired),
        count=count(fired & past),
        recent=age(same & pair),
        older=age(hit & pair),
        injury=age(hit & (b == v[a])),
        near_hits=count(past & same & pair),
    )
    if "h" in q:
        assert (q["gap"] <= 7).all()
    bits = np.zeros((len(r), 9), np.uint8)
    for mask, flag in ((fired, 4), (same & (b == j[a]), 1), (same & (b == f[a]), 2)):
        use = mask & ~past
        np.bitwise_or.at(bits, (a[use], dt[use]), flag)
    valid = bits >= 4
    double = bits == 7
    q["delay"] = np.where(double.any(1), double.argmax(1), 999)
    y = dict(
        shot=valid.any(1),
        either=(bits > 4).any(1),
        both=((bits & 5) == 5).any(1) & ((bits & 6) == 6).any(1),
        double=double.any(1),
        fatal=count((dt > 0) & (i == v[a]) & (g == 1) & (k == 1) & pair & valid[a, dt.clip(0, 8)]) > 0,
        win=d.win.to_numpy()[r] != v // 5,
    )
    assert (y["double"] <= y["both"]).all() and (y["both"] <= y["either"]).all()
    return y


def line(shooter, j, f, offset=0):
    start = eye(shooter)
    d1 = body(j) - start
    d2 = body(f) - start

    def el(ray):
        return np.rad2deg(np.arctan2(ray[:, 2], norm(ray[:, :2])))

    upper = np.minimum(el(eye(j) - start), el(eye(f) - start))
    lower = np.maximum(el(d1), el(d2))
    gap = abs(wrap(bearing(d1) - bearing(d2) + offset))
    width = np.rad2deg(np.arctan2(10, norm(d1)) + np.arctan2(10, norm(d2)))
    relative = gap / width.clip(min=0.05)
    overlap = (relative <= 1) & (lower <= upper)
    state = np.c_[
        gap.clip(max=15),
        relative.clip(max=5),
        relative <= 1,
        relative <= 0.5,
        (upper - lower).clip(-10, 5),
        lower <= upper,
        overlap,
        overlap & (relative <= 0.5),
    ]
    return state, overlap


def design(d, z, q, x, old):
    r, t, v, j, f = [q[k] for k in ("r", "t", "v", "j", "f")]
    a = np.arange(len(r))
    seen = screen(d, z, r, t, x, v, j, f)
    actor = x[a, v]
    main = x[a, j]
    second = x[a, f]

    def person(k):
        p = x[a, k]
        return np.c_[p[:, 5:12], p[:, 14], norm(p[:, :3] - old[a, k, :3])]

    def target(k):
        ray = body(x[a, k]) - eye(actor)
        az = abs(wrap(bearing(ray) - actor[:, 3]))
        pitch = np.rad2deg(np.arctan2(ray[:, 2], norm(ray[:, :2])))
        return np.c_[
            person(k),
            seen[a, k],
            np.log1p(norm(ray)),
            az,
            az <= 1,
            az <= 2,
            np.exp(-az),
            abs(pitch + actor[:, 4]).clip(max=12),
        ]

    us = np.arange(10)[None, :] // 5 == v[:, None] // 5
    live = x[:, :, 5] > 0
    base = np.c_[
        v // 5,
        (live & us).sum(1),
        (live & ~us).sum(1),
        (t - z["start"][r]) / 64,
        t >= z["plant"][r],
        q["gap"],
        q["count"],
        q["recent"],
        q["older"],
        q["injury"],
        q["near_hits"],
        q["clean"],
        person(v),
        target(j),
        target(f),
    ]
    current, now = line(actor, main, second)
    stale, then = line(old[a, v], old[a, j], old[a, f])
    _, targets = line(old[a, v], main, second)
    _, observer = line(actor, old[a, j], old[a, f])
    shifted, _ = line(actor, main, second, 5)
    joined = np.c_[base, current]
    change = np.c_[joined, stale, now & then, then & ~now, now & ~then, targets, observer]
    q.update(
        overlap=now,
        previous=then,
        persist=now & then,
        broken=then & ~now,
        entered=now & ~then,
        targets=targets,
        observer=observer,
        seen=seen[a, j] & seen[a, f],
        gap_deg=current[:, 0],
        ratio=current[:, 1],
        earlier=stale[:, 1],
    )
    for name, horizon in (("project", 6), ("reverse", -6)):
        projected = x.copy()
        projected[:, :, :3] += (x[:, :, :3] - old[:, :, :3]) * (horizon / 8)
        geometry, overlap = line(projected[a, v], projected[a, j], projected[a, f])
        q[name] = np.c_[change, geometry, overlap & now, ~overlap & now]
    return dict(
        base=base,
        line=joined,
        stale=np.c_[base, stale],
        shifted=np.c_[base, shifted],
        change=change,
        project=q.pop("project"),
        reverse=q.pop("reverse"),
    )


def prehit(rows, d, z, b):
    """Retrospective only. The future shot, shooter and victim are given."""
    r, t, v, j = [b[k] for k in ("r", "tick", "i", "j")]
    code = (r * 10 + v) * 10**7 + t
    order = np.lexsort((j, code))
    u = order[np.r_[True, np.diff(code[order]) != 0]]
    r, t, v, j = [arr[u] for arr in (r, t, v, j)]
    a, e = window(z["raw"], r, t - 1, 1)
    _, _, s, f, g, k, h = e.T
    trigger = np.bincount(a[(s == v[a]) & (g == 1) & (k == 2)], minlength=len(r)) > 0
    harm = (s == v[a]) & (g == 1) & (k == 0) & (h > 0) & (f >= 0) & (f // 5 != s // 5)
    hits = np.zeros((len(r), 10), bool)
    hits[a[harm], f[harm]] = True
    rr, at, who, target, gun, event, hp = z["raw"].T
    injury = (who >= 0) & (target >= 0) & (who // 5 != target // 5) & (gun == 1) & (event == 0) & (hp > 0)
    start = np.full(len(d), 10**9)
    np.minimum.at(start, rr[injury], at[injury])
    first_hit = t == start[r]
    idx = np.arange(len(r))
    assert hits[idx, j].all()
    hits[idx, j] = False
    multiple = hits.any(1)
    snapshots = {}
    for lag in (32, 16, 8, 1):
        x = b["x"][u, b["off"].searchsorted(-lag)].astype(float)
        alive = (
            (x[:, :, 5] > 0) & (np.arange(10)[None, :] // 5 == j[:, None] // 5) & (np.arange(10)[None, :] != j[:, None])
        )
        i, other = np.nonzero(alive)
        _, lineup = line(x[i, v[i]], x[i, j[i]], x[i, other])
        pair = np.zeros_like(hits)
        pair[i, other] = lineup
        snapshots[lag] = (pair, alive)
        for name, mask in (("wounds", trigger), ("first_hit", trigger & first_hit)):
            any_line = pair.any(1)
            rows.append(
                dict(
                    kind="retrospective",
                    scope=name,
                    lag=lag,
                    n=mask.sum(),
                    rounds=len(np.unique(r[mask])),
                    double=multiple[mask].sum(),
                    lined=any_line[mask].sum(),
                    captured=(multiple & any_line & mask).sum(),
                    matched=(hits & pair)[mask].any(1).sum(),
                )
            )
    for begin, end in ((32, 16), (16, 8), (8, 1)):
        previous = snapshots[begin][0]
        now, alive = snapshots[end]
        lost = previous.any(1) & ~(previous & alive).any(1)
        persists = (previous & now).any(1)
        broken = (previous & alive).any(1) & ~now.any(1)
        for name, mask in (("wounds", trigger), ("first_hit", trigger & first_hit)):
            pa = mask & broken
            pb = mask & persists
            assert not (pa & pb).any()
            g, levels = pd.factorize(d.series.iloc[r[pa | pb]])
            count = len(levels)
            draws = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)

            def estimate(use, pa=pa, pb=pb, g=g, draws=draws):
                mass = draws @ np.bincount(g, use[pa | pb])
                total = draws @ np.bincount(g, (use & multiple)[pa | pb])
                return total / np.where(mass > 0, mass, np.nan)

            low, high = np.nanquantile(estimate(pa) - estimate(pb), [0.025, 0.975])
            rows.append(
                dict(
                    kind="prebreak",
                    scope=name,
                    start_lag=begin,
                    lag=end,
                    n=pa.sum(),
                    comparison=pb.sum(),
                    loss=(lost & mask).sum(),
                    double=multiple[pa].sum(),
                    persistent=multiple[pb].sum(),
                    observed=multiple[pa].mean(),
                    base=multiple[pb].mean(),
                    gain=multiple[pa].mean() - multiple[pb].mean(),
                    low=low,
                    high=high,
                )
            )
    for name, mask in dict(
        opening=first_hit & multiple & trigger & (snapshots[8][0] & hits).any(1),
        separated=first_hit & trigger & ~multiple & snapshots[16][0].any(1) & ~snapshots[8][0].any(1),
    ).items():
        if mask.any():
            i = np.flatnonzero(mask)[0]
            game = d.iloc[r[i]]
            print(
                "retrospective",
                name,
                game.pair,
                game["map"],
                game["round"],
                t[i],
                "CT" if v[i] >= 5 else "T",
                v[i] % 5 + 1,
                "victim",
                j[i] % 5 + 1,
                "other",
                np.flatnonzero(hits[i]) % 5 + 1,
                "overlap",
                [(lag, (np.flatnonzero(data[0][i]) % 5 + 1).tolist()) for lag, data in snapshots.items()],
                flush=True,
            )


def refit(models, y, group, cv, strict):
    names = list(y)
    truth = np.column_stack(list(y.values())).astype(float)
    p = {}
    for key, x in models.items():
        if not strict and key not in ("base", "line", "change", "project"):
            continue
        pred = np.full_like(truth, np.nan)
        stage = np.full(len(x), np.nan)
        for a, b in cv:
            train, test = a[group], b[group]
            assert not (train & test).any() and np.isnan(pred[test]).all()
            left, right = scale(x, train, test)
            pred[test] = expit(right @ logits(left, truth[train], steps=12))
            ytrain = y["double"][train & y["either"], None].astype(float)
            beta = logits(left[y["either"][train]], ytrain, steps=12)
            stage[test] = expit(right @ beta)[:, 0] * pred[test, names.index("either")]
        assert np.isfinite(pred).all() and np.isfinite(stage).all()
        p[key] = dict(zip(names, pred.T, strict=True), stage=stage)
    return p


def groups(q):
    each = np.ones(len(q["r"]), bool)
    once = first(q["r"], q["t"], np.zeros(len(each)), each)
    return dict(
        all=each,
        first=np.isin(np.arange(len(each)), once),
        clean=q["clean"],
        untouched=q["untouched"],
        overlap=q["overlap"],
        no_line=~q["overlap"],
        previous=q["previous"],
        broken=q["broken"],
        persist=q["persist"],
        entered=q["entered"],
        clean_broken=q["clean"] & q["broken"],
        clean_persist=q["clean"] & q["persist"],
        clean_overlap=q["clean"] & q["overlap"],
        targets_broke=q["broken"] & ~q["targets"] & q["observer"],
        actor_broke=q["broken"] & q["targets"] & ~q["observer"],
        seen=q["seen"],
        tight=q["overlap"] & (q["ratio"] <= 0.5),
    )


def contrast(rows, d, r, y, scope, a, b, ref=None):
    ix = a | b
    assert not (a & b).any()
    g, series = pd.factorize(d.series.iloc[r[ix]])
    s = len(series)
    draws = np.random.default_rng(16).multinomial(s, np.ones(s) / s, size=5000)

    def rates(values, mask):
        mass = draws @ np.bincount(g, mask[ix])
        total = draws @ np.bincount(g, (values * mask)[ix])
        return total / np.where(mass > 0, mass, np.nan)

    for target in ("double", "either", "fatal", "win"):
        value = y[target].astype(float)
        if ref is not None:
            value -= ref[target]
        x, z = rates(value, a), rates(value, b)
        low, high = np.nanquantile(x - z, [0.025, 0.975])
        left, right = value[a].mean(), value[b].mean()
        rows.append(
            dict(
                kind="contrast" if ref is None else "residual",
                scope=scope,
                target=target,
                n=a.sum(),
                comparison=b.sum(),
                observed=left,
                base=right,
                gain=left - right,
                low=low,
                high=high,
                series=s,
            )
        )


def counts(rows, d, r, y, scope, mask, kind="counts"):
    rows.append(
        dict(
            kind=kind,
            scope=scope,
            n=mask.sum(),
            rounds=len(np.unique(r[mask])),
            series=d.series.iloc[r[mask]].nunique(),
            **{k: v[mask].sum() for k, v in y.items()},
        )
    )


def follow(rows, d, z, b, q, x, y):
    a = np.flatnonzero(q["overlap"] & (b["off"][q["h"]] <= 56))
    ix, h, r, t, v, j, f = [q[k][a] for k in ("ix", "h", "r", "t", "v", "j", "f")]
    np.testing.assert_array_equal(b["off"][h + 1], b["off"][h] + 8)
    after = b["x"][ix, h + 1].astype(float)
    u = np.arange(len(a))
    ended = z["end"][r] <= t + 8
    alive = (after[u, v, 5] > 0) & (after[u, j, 5] > 0) & (after[u, f, 5] > 0)
    retained = alive & ~ended
    killed = ~alive & ~ended
    _, remain = line(after[u, v], after[u, j], after[u, f])
    _, targets = line(x[a, v], after[u, j], after[u, f])
    _, observer = line(after[u, v], x[a, j], x[a, f])
    broken = retained & ~remain
    persist = retained & remain
    original = {k: values[a] for k, values in y.items()}
    for name, mask in dict(
        all=u >= 0, ended=ended, death=killed, survive=retained, persist=persist, broken=broken
    ).items():
        counts(rows, d, r, original, name, mask, "landmark")
    update = dict(r=r, t=t + 8, v=v, j=j, f=f)
    later = outcomes(d, z, update)
    no_hit = ~original["either"]
    for name, mask in dict(
        persist=persist,
        broken=broken,
        targets_broke=broken & ~targets & observer,
        actor_broke=broken & targets & ~observer,
        no_hit_persist=no_hit & persist,
        no_hit_broken=no_hit & broken,
        clean_persist=persist & update["clean"],
        clean_broken=broken & update["clean"],
    ).items():
        counts(rows, d, r, later, name, mask, "later")
    contrast(rows, d, r, later, "fixed_break", broken, persist)
    contrast(rows, d, r, later, "fixed_no_hit", broken & no_hit, persist & no_hit)


def assess(rows, d, q, y, p, m, split):
    tests = [
        ("line", "base"),
        ("line", "stale"),
        ("line", "shifted"),
        ("change", "line"),
        ("project", "line"),
        ("project", "change"),
        ("project", "reverse"),
        ("project", "base"),
    ]
    for scope in ("all", "first", "clean", "untouched", "overlap", "previous", "seen"):
        if split != "strict" and scope != "all":
            continue
        mask = m[scope]
        ci = bootstrap(d, q["r"][mask])

        def score(model, ref, target, head, base, mask=mask, scope=scope, ci=ci):
            obs = y[target][mask]
            pred = p[model][head][mask]
            old = p[ref][base][mask]
            error = (pred - obs) ** 2
            prior = (old - obs) ** 2
            rows.append(
                dict(
                    kind="score",
                    scope=scope,
                    split=split,
                    model=model,
                    ref=ref,
                    target=target,
                    head=head,
                    old=base,
                    n=mask.sum(),
                    observed=obs.mean(),
                    pred=pred.mean(),
                    score=error.mean(),
                    base=prior.mean(),
                    **ci(prior - error),
                )
            )

        for model, ref in tests:
            if model not in p or ref not in p:
                continue
            if scope != "all" and (model, ref) not in (("line", "base"), ("project", "base"), ("project", "line")):
                continue
            for target in list(y) if scope == "all" else ["double", "either", "win"]:
                score(model, ref, target, target, target)
            score(model, ref, "double", "stage", "stage")
        for model in ("base", "line", "project"):
            score(model, model, "double", "stage", "double")
    for key in ("double", "stage", "win"):
        print(
            split,
            key,
            {
                name: round(float(((val[key] - y["double" if key == "stage" else key]) ** 2).mean()), 6)
                for name, val in p.items()
            },
            flush=True,
        )


def alerts(rows, d, q, y, p):
    r, t = q["r"], q["t"]
    for name in ("base", "line", "project"):
        for head in ("stage", "double"):
            pred = p[name][head]
            for cut in (0.02, 0.05, 0.1, 0.2):
                ix = first(r, t, pred, pred >= cut)
                if len(ix) == 0:
                    continue
                hits = ix[y["double"][ix]]
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        model=name,
                        head=head,
                        n=len(ix),
                        rounds=len(np.unique(r)),
                        cut=cut,
                        hits=len(hits),
                        miss=len(ix) - len(hits),
                        pred=pred[ix].mean(),
                        observed=len(hits) / len(ix),
                        lead=np.median(q["delay"][hits]) / 64 if len(hits) else np.nan,
                    )
                )
    for name, mask in dict(
        clean=q["clean"] & y["double"],
        untouched=q["untouched"] & y["double"],
        miss=q["clean"] & ~y["either"],
        broken=q["broken"] & y["double"],
        persist=q["persist"] & y["double"],
    ).items():
        if not mask.any():
            continue
        prob = p["line"]["stage"]
        i = np.flatnonzero(mask)[prob[mask].argmax()]
        game = d.iloc[r[i]]
        print(
            name,
            game.pair,
            game["map"],
            game["round"],
            t[i],
            "CT" if q["v"][i] >= 5 else "T",
            q["v"][i] % 5 + 1,
            "targets",
            q["j"][i] % 5 + 1,
            q["f"][i] % 5 + 1,
            round(prob[i].item(), 4),
            {k: round(q[k][i].item(), 3) for k in ("earlier", "ratio", "seen", "delay", "recent")},
            {k: int(y[k][i]) for k in ("fatal", "win")},
            flush=True,
        )


def main():
    d, z = load()
    b = read()
    rows = []
    prehit(rows, d, z, b)
    q, x, old = clocks(rows, b, z)
    y = outcomes(d, z, q)
    models = design(d, z, q, x, old)
    m = groups(q)
    for name, mask in m.items():
        counts(rows, d, q["r"], y, name, mask)
    print(rows[1], flush=True)
    contrast(rows, d, q["r"], y, "break", q["broken"], q["persist"])
    contrast(rows, d, q["r"], y, "clean_break", m["clean_broken"], m["clean_persist"])
    follow(rows, d, z, b, q, x, y)
    group, plan = folds(d, q["r"])
    for split, cv in plan.items():
        p = refit(models, y, group, cv, split == "strict")
        assess(rows, d, q, y, p, m, split)
        if split == "strict":
            alerts(rows, d, q, y, p)
            contrast(rows, d, q["r"], y, "break", q["broken"], q["persist"], p["base"])
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
