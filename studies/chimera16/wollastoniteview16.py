"""Wollastonite. Can another friendly screen separate exits from rival movement?

Two development cohorts 16 ticks after a fresh gun injury. Use Bustamite
landmark eligibility and controls. Lost starts with a camera contact at
injury and none now. Classify the completed change. Forward starts with a
contact now, predicts change to +32 ticks, 250 ms later. Select the screen
contact closest to horizontal aim at the start of each interval. The
contact need not be the injury source. Death, prior obstruction and round
end compete with a geometrical break. Require both alive at the end and a
clear static head or torso ray from rival eye initially, both blocked at
the end. No smoke in this static decomposition. Freeze each endpoint to
label own-only, rival-only or other breaks. Only means moving one endpoint
to its observed destination suffices and moving the other alone does not.
This does not establish causality, intent or which player moved first.

For lost, probe static cover under the wounded player's already observed
displacement since injury. For forward, project the last 8 ticks as in
Bustamite. Use nine hypothetical ranges and a coarse 5-degree anonymous
screen bearing. No true rival range, hidden opponent state or target
identity in forecasts. Starting and ending poses are labels only where
unavailable to the team. Controls include public casualties, recent
friendly gunfire and movement, estimated camera contacts and centering.
Match adds teammate camera reports within 8 degrees of any candidate on
the wounded player's initial bearing, including persistence, cross-angle,
and recent shot combinations. Negative controls reverse the wounded
player displacement or turn the old ray 45 degrees for lost probes.
Stale uses teammate reports eight ticks earlier and
rotate displaces the reported bearings by 45 degrees. Retain current
centering and shot indicators in both controls. The observed
teammate cameras proxy potential information, without assuming perception
or actual communication. These forecasts are offline replay probes.

Primary comparison adds match to sight controls. Separate physical breaks
from the competing risk of a casualty. Other targets include another
teammate's estimated screen of the selected rival at interval end,
teammate gun damage to the original source strictly before the wounded
player falls by +64, that player's survival to +64 and team round win.
Joint requires timely help and survival. Focus is timely damage to
the selected screen contact, which can differ from the source.
Volley requires a previous friendly shot in ticks +1 to +16 by that
same helper. Reaction requires no such shot by the helper. Count any
qualifying hit before death. Both can occur with several helpers.
Retained and acquired distinguish whether any current teammate also
had screen contact on that rival at the interval start. Shared and
unshared use that spectator status as scoring subsets only. Same in
lost is a concurrent estimate. In forward it is a future outcome. Attributed scores use the ratio
of predicted own-only to either exclusive cause, evaluated only on
observed exclusive breaks. That is a retrospective diagnostic. Predictions
are trained on all eligible cases within each family. Strict excludes both
teams, tournament and map. Teams permits map. Maps excludes map only.
Positive Brier gain means lower error, 5000 paired series resamples with
fixed predictions. Calls take earliest qualifying case per round and
highest probability on ties. Examples show absolute ticks and one-based
slots. Lead is median seconds to a timely hit. Exploratory and overlapping.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bustamiteview16 import (
    OUT,
    assemble,
    body,
    bootstrap,
    decomposition,
    direction,
    events,
    first,
    fit,
    folds,
    initial,
    link,
    load,
    norm,
    rays,
    read,
    reports,
    status,
    window,
    wrap,
)
from sight16 import TriangleMesh, clear, rtcore_scene

FILE = OUT / "wollastoniteview.csv"
RANGES = np.array([128, 192, 256, 384, 512, 768, 1024, 1536, 2048], dtype="f")


def match(nose, probe, report, corner):
    origin, a, e, seen = report
    delta = probe[:, None] - origin[:, :, None]
    distance = norm(delta)
    eligible = (distance >= 64) & (distance <= 3072) & seen[:, :, None]
    face = direction(a + corner, e)
    cos = (delta * face[:, :, None]).sum(-1) / distance.clip(min=1)
    err = np.rad2deg(np.arccos(np.where(eligible, cos, -1).max(-1).clip(-1, 1)))
    ok = err <= 8
    transverse = abs((face * nose[:, None]).sum(-1)) < np.cos(np.deg2rad(30))
    return ok, transverse, err


def probes(scene, start, finish, candidate):
    """How many initially open hypothetical ranges would now be blocked?"""
    source = candidate.copy()
    source[:, :, 2] += 19

    def visible(target):
        point = np.broadcast_to(target[:, None], source.shape)
        return clear(scene, source.reshape(-1, 3), point.reshape(-1, 3)).reshape(source.shape[:2])

    def eyes(x):
        v = x[:, :3].copy()
        v[:, 2] += 64 - 18 * x[:, 11]
        return v

    origin = np.broadcast_to(eyes(start)[:, None], source.shape)
    usable = clear(scene, origin.reshape(-1, 3), candidate.reshape(-1, 3)).reshape(origin.shape[:2])
    initial = usable & (visible(eyes(start)) | visible(body(start)))
    final = visible(eyes(finish)) | visible(body(finish))
    mass = initial.sum(1)
    fraction = (initial & ~final).sum(1) / mass.clip(min=1)
    return np.c_[mass, fraction, fraction >= 0.5]


def data(d, z, t, pose, ix, family, controls, y):
    _, old, mid, cur, nxt, prior, middle, now = pose
    future = family == "forward"
    start = (cur if future else old)[ix]
    finish = (nxt if future else cur)[ix]
    screen = (now if future else prior)[ix]
    end_view = (t["later_screen"] if future else now)[ix]
    n = len(ix)
    w = np.arange(n)
    r, i, tick = [t[k][ix] for k in ("r", "i", "now")]
    friend = np.arange(10)[None, :] // 5 == i[:, None] // 5
    mates = friend & (np.arange(10)[None, :] != i[:, None]) & (cur[ix, :, 5] > 0)

    def report(x, v):
        origin, a, e = reports(x[ix], v[ix], friend)
        return origin, a, e, v[ix].any(2) & mates

    old_r, mid_r, now_r = [report(x, v) for x, v in ((old, prior), (mid, middle), (cur, now))]
    initial = now_r if future else old_r
    anchor, az, el, _ = initial
    ray = direction(az, el)[w, i]
    points = anchor[w, i, None] + ray[:, None] * RANGES[None, :, None]
    # Spectator labels. This index never enters predictors.
    dx = body(start) - anchor[w, i, None]
    error = abs(wrap(np.rad2deg(np.arctan2(dx[:, :, 1], dx[:, :, 0])) - start[w, i, 3, None]))
    assert screen[w, i].any(1).all()
    who = np.where(screen[w, i], error, np.inf).argmin(1)
    if future:
        np.testing.assert_array_equal(who, t["subject"][ix])
    pair = (finish[w, i, 5] > 0) & (finish[w, who, 5] > 0) & (z["end"][r] >= tick + 16 * future)
    geometry = np.zeros((n, 4), bool)
    cast = np.zeros((n, 3))
    reverse = np.zeros_like(cast)
    offset = np.zeros_like(cast)
    turned = az[w, i] + np.random.default_rng(16).choice([-45.0, 45.0], size=n)
    shifted = anchor[w, i, None] + direction(turned, el[w, i])[:, None] * RANGES[None, :, None]
    for name, u in d.iloc[r].groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        geometry[u] = decomposition(scene, start[u, who[u]], finish[u, who[u]], start[u, i[u]], finish[u, i[u]])
        if not future:
            a = start[u, i[u]]
            b = finish[u, i[u]]
            back = b.copy()
            back[:, :3] = 2 * a[:, :3] - b[:, :3]
            cast[u] = probes(scene, a, b, points[u])
            reverse[u] = probes(scene, a, back, points[u])
            offset[u] = probes(scene, a, b, shifted[u])
        del mesh, scene, tri
    opened, remains, own, rival = geometry.T
    physical = pair & opened & ~remains
    mine = physical & own & ~rival
    theirs = physical & rival & ~own
    exact = (end_view[w, :, who] & mates).any(1) & (z["end"][r] >= tick + 16 * future)
    earlier = (screen[w, :, who] & mates).any(1)
    # Spectator event labels for the selected contact and timing.
    a, e = window(z["raw"], r, tick, 48)
    _, moment, s, v, g, kind, hp = e.T
    age = moment - tick[a]
    support = (s >= 0) & (s // 5 == i[a] // 5) & (s != i[a]) & (v == who[a]) & (g == 1) & (kind == 0) & (hp > 0)
    fast = support & (age > 0) & (age < t["loss"][ix][a])
    firing = t["fire"][ix] < 16
    volley = firing[a, s]

    def present(mask):
        return np.bincount(a[mask], minlength=n) > 0

    focus = present(fast)
    active = present(fast & volley)
    reaction = present(fast & ~volley)
    assert np.array_equal(focus, active | reaction)
    hit = y["early"][ix]
    source = who == t["source"][ix]
    np.testing.assert_array_equal(hit[source], focus[source])
    outcomes = dict(
        own=mine,
        rival=theirs,
        cover=physical,
        other=physical & ~(mine | theirs),
        casualty=~pair,
        same=exact,
        retained=exact & earlier,
        acquired=exact & ~earlier,
        focus=focus,
        volley=active,
        reaction=reaction,
        overlap=active & reaction,
        early=hit,
        joint=y["joint"][ix],
        survive=y["survive"][ix],
        win=y["win"][ix],
        pressure=t["pressure"][ix],
    )
    assert np.array_equal(physical, mine | theirs | outcomes["other"])
    # All remaining predictors are anonymous and available by +16.
    close = now_r[3] & (abs(wrap(cur[ix, :, 3] - now_r[1])) <= 5)
    fire = firing
    old_contact, mid_contact, current = [x[3] for x in (old_r, mid_r, now_r)]
    existing = controls["project" if future else "move"][ix]
    move = np.c_[
        existing,
        screen[w, i].sum(1),
        abs(wrap(start[w, i, 3] - az[w, i])),
        (cur[ix, i, 11] - old[ix, i, 11]),
        norm(cur[ix, i, :2] - old[ix, i, :2]),
    ]
    if not future:
        old_delta = cur[ix, i, :2] - old[ix, i, :2]
        along = (old_delta * ray[:, :2]).sum(1)
        side = abs(old_delta[:, 0] * ray[:, 1] - old_delta[:, 1] * ray[:, 0])
        move = np.c_[move, along, side]
    cover = move if future else np.c_[move, cast]
    base = np.c_[
        cover,
        old_contact.sum(1),
        mid_contact.sum(1),
        current.sum(1),
        (current & old_contact).any(1),
        (current & mid_contact).any(1),
        (current & close).any(1),
        (current & fire).any(1),
        (current & fire & close).any(1),
    ]
    rng = np.random.default_rng(16)
    wrong = rng.choice([-45.0, 45.0], size=mates.shape)
    previous = match(ray, points, old_r, 0)[0]
    middle_ok = match(ray, points, mid_r, 0)[0]

    def add(report, corner, history):
        ok, transverse, err = match(ray, points, report, corner)
        values = np.c_[
            base,
            ok.any(1),
            (ok & transverse).any(1),
            (ok & history).any(1),
            (ok & fire).any(1),
            (ok & close).any(1),
            np.maximum(0, 1 - err.min(1) / 20),
        ]
        return values, ok

    aligned, ok = add(now_r, 0, middle_ok)
    stale, _ = add(mid_r, 0, previous)
    rotate, _ = add(now_r, wrong, match(ray, points, mid_r, wrong)[0])
    designs = dict(move=move, sight=base, match=aligned, stale=stale, rotate=rotate)
    if not future:
        designs["probes"] = cover
        designs["reverse"] = np.c_[move, reverse]
        designs["offset"] = np.c_[move, offset]
    assert all(np.isfinite(x).all() for x in designs.values())
    matched = ok.any(1)
    active = current.any(1)
    fresh = (ok & ~middle_ok).any(1)
    exclusive = mine | theirs
    fraction = t["fraction"][ix] if future else cast[:, 1]
    masks = dict(
        all=w >= 0,
        first=np.isin(w, first(r, tick, w * 0, w >= 0)),
        matched=matched,
        mismatch=active & ~matched,
        absent=~active,
        fresh=fresh,
        persist=(ok & middle_ok).any(1),
        fire=(ok & fire).any(1),
        quiet=matched & ~(ok & fire).any(1),
        clean=t["source_live"][ix] & ~t["immediate"][ix],
        exclusive=exclusive,
        own=mine,
        rival=theirs,
        same=exact,
        retained=exact & earlier,
        acquired=exact & ~earlier,
        focus=focus,
        volley=active,
        reaction=reaction,
        overlap=active & reaction,
        screen=active,
        own_probe=fraction > 0,
        none=fraction == 0,
        source=source,
        shared=earlier,
        unshared=~earlier,
        matching_source=matched & (who == t["source"][ix]),
        distinct=~matched & (who == t["source"][ix]),
        screen_single=screen[w, i].sum(1) == 1,
    )
    return designs, outcomes, masks, dict(r=r, i=i, tick=tick, frac=fraction, h=t["h"][ix], loss=t["loss"][ix])


def descriptive(rows, d, family, y, m, k):
    r = k["r"]
    for scope, mask in m.items():
        rows.append(
            dict(
                kind="groups",
                family=family,
                scope=scope,
                n=mask.sum(),
                rounds=len(np.unique(r[mask])),
                **{key: value[mask].sum() for key, value in y.items()},
                matched=m["matched"][mask].sum(),
                fraction=k["frac"][mask].mean(),
            )
        )
    for a, b in (("matched", "mismatch"), ("own", "rival"), ("own_probe", "none"), ("fire", "quiet")):
        use = m[a] | m[b]
        g, levels = pd.factorize(d.series.iloc[r[use]])
        n = len(levels)
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)

        def rate(mask, val, g=g, draws=draws):
            mass = np.bincount(g, mask)
            num = np.bincount(g, val * mask)
            denom = draws @ mass
            return num.sum() / mass.sum(), (draws @ num) / np.where(denom > 0, denom, np.nan)

        for target, v in {**y, "matched": m["matched"]}.items():
            if (a == "own" and target in ("own", "rival", "cover", "casualty", "other")) or (
                a != "own" and target == "matched"
            ):
                continue
            left, lv = rate(m[a][use], v[use])
            right, rv = rate(m[b][use], v[use])
            low, high = np.nanquantile(lv - rv, [0.025, 0.975])
            rows.append(
                dict(
                    kind="contrast",
                    family=family,
                    scope=a,
                    ref=b,
                    series=n,
                    n=m[a].sum(),
                    comparison=m[b].sum(),
                    target=target,
                    observed=left,
                    base=right,
                    gain=left - right,
                    low=low,
                    high=high,
                )
            )


def calls(rows, d, family, y, m, k, p):
    r = k["r"]
    for target, cuts in (("early", (0.1, 0.2, 0.3)), ("own", (0.08, 0.15, 0.25)), ("same", (0.25, 0.5, 0.75))):
        for model in ("sight", "match"):
            q = p[model][:, list(y).index(target)]
            for cut in cuts:
                a = first(r, k["tick"], q, q >= cut)
                if not len(a):
                    continue
                good = a[y[target][a]]
                rows.append(
                    dict(
                        kind="call",
                        family=family,
                        target=target,
                        model=model,
                        cut=cut,
                        n=len(a),
                        rounds=len(np.unique(r)),
                        hits=len(good),
                        miss=len(a) - len(good),
                        pred=q[a].mean(),
                        observed=len(good) / len(a),
                        lead=np.median(k["h"][good]) / 64 if target == "early" and len(good) else np.nan,
                    )
                )
                if model != "match" or target != "early" or cut != 0.2:
                    continue
                for label, eligible in dict(hit=y["early"], miss=~y["early"]).items():
                    ids = a[eligible[a] & m["matched"][a]]
                    if len(ids):
                        j = ids[q[ids].argmax()]
                        game = d.iloc[r[j]]
                        print(
                            "example",
                            family,
                            label,
                            game.pair,
                            game["map"],
                            game["round"],
                            k["tick"][j],
                            "CT" if k["i"][j] >= 5 else "T",
                            k["i"][j] % 5 + 1,
                            round(q[j], 4),
                            "hit",
                            k["h"][j],
                            "death",
                            k["loss"][j] if k["loss"][j] <= 48 else None,
                            {name: int(v[j]) for name, v in y.items()},
                            flush=True,
                        )


def evaluate(rows, d, family, split, p, y, m, k):
    r = k["r"]
    truth = np.column_stack(list(y.values())).astype(float)
    tests = [("match", "sight"), ("sight", "move"), ("match", "stale"), ("match", "rotate")]
    if family == "lost":
        tests.extend([("probes", "move"), ("probes", "reverse"), ("probes", "offset"), ("sight", "probes")])
    if split == "strict":
        calls(rows, d, family, y, m, k, p)
    for scope in ("all", "first", "clean", "screen", "screen_single", "source", "shared", "unshared", "exclusive"):
        if split != "strict" and scope not in ("all", "exclusive"):
            continue
        mask = m[scope]
        ci = bootstrap(d, r[mask])
        for model, ref in tests:
            if scope not in ("all", "exclusive") and (model, ref) != ("match", "sight"):
                continue
            for j, key in enumerate(y):
                if key == "overlap":
                    continue
                if (
                    scope != "exclusive"
                    and model == "probes"
                    and key not in ("own", "rival", "cover", "early", "survive", "win")
                ):
                    continue
                if scope == "exclusive":
                    if j != 0:
                        continue
                    key = "attribution"

                    def fraction(x, mask=mask):
                        return x[mask, 0] / x[mask, :2].sum(1).clip(min=1e-8)

                    q = fraction(p[model])
                    old = fraction(p[ref])
                else:
                    if scope != "all" and key not in ("own", "rival", "same", "early", "focus", "survive", "win"):
                        continue
                    q = p[model][mask, j]
                    old = p[ref][mask, j]
                val = truth[mask, j]
                loss = (val - q) ** 2
                base = (val - old) ** 2
                rows.append(
                    dict(
                        kind="score",
                        family=family,
                        split=split,
                        scope=scope,
                        n=mask.sum(),
                        rounds=len(np.unique(r[mask])),
                        target=key,
                        model=model,
                        ref=ref,
                        score=loss.mean(),
                        base=base.mean(),
                        pred=q.mean(),
                        observed=val.mean(),
                        **ci(base - loss),
                    )
                )


def main():
    d, z = load()
    b = read()
    q = link(z, b)
    rows = []
    t, pet, x, _ = assemble(d, z, q, 16, rows)
    t["base"] = x["both"]
    y = events(z, t, pet, 16)
    pose = rays(d, b, z, t, initial(b))
    controls, masks, _, _ = status(z, t, pose, y)
    for family in ("lost", "forward"):
        ix = np.flatnonzero(masks["lost" if family == "lost" else "contact"])
        designs, outcomes, subset, meta = data(d, z, t, pose, ix, family, controls, y)
        descriptive(rows, d, family, outcomes, subset, meta)
        truth = np.column_stack(list(outcomes.values())).astype(float)
        group, plan = folds(d, meta["r"])
        for split, cv in plan.items():
            p = fit(designs, truth, group, cv)
            print(
                family,
                split,
                len(ix),
                {name: round(((value[:, 0] - truth[:, 0]) ** 2).mean(), 6) for name, value in p.items()},
                flush=True,
            )
            evaluate(rows, d, family, split, p, outcomes, subset, meta)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
