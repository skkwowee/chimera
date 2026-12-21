"""Does a CT close on the T-heavy site after a cue? Development only.

At t, pick the site with greater T access, including a carrier bonus as
in pressmove16. No future plant or destination enters that choice.
Use t-1..t cue opportunities and compare t-2..t-1, team totals and a
cyclic reassignment among CTs alive at t. The latest step per half-second
is tested against interpolated listener positions and reported radius.
Gunfire uses proximity, sight uses pastview16 possible lines. These are
spectator proxies, not receipt, intent, or evidence of causation.

Forecast an observed approach at t+5 from t. Require 300 units both
displaced and closer, differential progress of 350 vs other site, and
no large route jump. Within 300 at t an approach is impossible, so
keep such players at probability zero without fitting. Death or no subsequent
sample means no observed approach. Include postplant endpoints. Audit
missing nonterminal endpoints and an endpoint-survivor sensitivity.
Ranking is conditional on at least one mover. Separately forecast T win
at t+5 only on paired, still preplant snapshots. There, prior movement
and actual responses are now known, and current pressure is recomputed.
No movement predictions are stacked. Pointwise series bootstrap on fixed
held predictions. Core map and team splits reuse the same outcomes.
Contrast rows compare exposed and unexposed CTs within a snapshot,
giving equal weight to snapshots with both. Residual subtracts the
reference model's forecast difference. Gun threshold .3 in proximity
units, site_step .35 in site-access units. Quiet excludes recent CT fire,
gunfire proximity and potential sight. Slow start means <60 units of
travel in the last second. Far means nearer to the other site.
Geometry includes nearby T speed, proximity, and approach. Plus_steps
adds all assigned cues to geometry. Running omits only assigned steps
and still gets squad totals. No_gun removes assigned T gunfire only.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from pressmove16 import centers
from pressmove16 import design as pressure_design
from rotateroute16 import bootstrap, cues
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def build(d, h):
    with np.load(OUT / "pressgrid-local.npz") as f:
        dist, live, nav, bomb = [f[k] for k in ("dist", "live", "nav", "carrier")]
        np.testing.assert_array_equal(f["ages"], [128, 64, 0])
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    pre = h[:, -1, :, 13].max(1) == 0
    r = np.flatnonzero(pre & (live[:, 5:].sum(1) >= 2))
    q = np.arange(len(r))
    x = h[r, -1]
    alive = live[r]
    ct = alive[:, 5:]
    access = np.exp(-dist[r, :, -1, :, 0] / 900) * alive[:, None]
    strength = (access[:, :, :5] * (1 + 1.5 * bomb[r, None, :5])).sum(2)
    target = strength.argmax(1)
    order = np.c_[target, 1 - target]
    route = dist[r[:, None], order, ..., 0]
    current = route[:, :, -1, 5:]
    center = centers(d.iloc[r])[q, target]
    rel = center[:, None] - x[:, 5:, :2]
    yaw = np.deg2rad(x[:, 5:, 3])
    face = np.cos(np.arctan2(rel[:, :, 1], rel[:, :, 0]) - yaw)
    near = np.exp(-np.linalg.norm(x[:, 5:, None, :3] - x[:, None, :5, :3], axis=-1) / 800) * alive[:, None, :5]
    (recent, total), (early, older) = cues(h, r, alive, route, near)
    peer = peer_index(alive)[:, 5:] - 5
    i, j = np.where(ct)
    assert (peer[i, j] != j).all()
    clock = d.seconds.to_numpy()[r]
    steps = np.linalg.norm(np.diff(h[r, -5:, 5:, :3], axis=1), axis=3)
    speed = steps[:, -2:].sum(1)
    trend = -np.diff(route[:, :, :, 5:], axis=2).clip(-260, 260)
    counts = alive.reshape(-1, 2, 5).sum(2)
    reach = np.exp(-current / 900) * ct[:, None]
    field = reach.sum(2)
    rank = ((current[i, 0] < current[i, 0, j, None]) & ct[i]).sum(1)
    start = speed < 60
    far = current[:, 0] > current[:, 1]
    move = np.c_[
        clock[i],
        counts[i],
        rank,
        far[i, j],
        start[i, j],
        current[i, :, j],
        dist[r[i, None], order[i], -1, j[:, None] + 5, 1],
        trend[i, :, :, j].reshape(len(i), -1),
        steps[i, :, j],
        face[i, j],
        x[i, j + 5, 5],
        x[i, j + 5, 7],
        x[i, j + 5, 11],
        strength[i].max(1),
        strength[i].min(1),
        field[i],
        near[i, j].sum(1),
        near[i, j].max(1),
        (near[i, j] * access[i, target[i], :5]).sum(1),
    ]
    team = np.c_[move, total[i], older[i]]
    a = recent[i, j]
    forms = dict(
        move=move,
        team=team,
        actual=np.c_[team, a],
        wrong=np.c_[team, recent[i, peer[i, j]]],
        lag=np.c_[team, early[i, j]],
        no_step=np.c_[team, a[:, 2:]],
        no_gun=np.c_[team, a[:, [0, 1, 4, 5, 6]]],
        no_view=np.c_[team, a[:, [0, 1, 2, 3, 6]]],
        no_own=np.c_[team, a[:, :6]],
    )
    # Is a nearby runner sufficient? Use the observed 1100-unit radius
    # at both half-second endpoints with and without a T speed threshold.
    # Keep continuous T motion around each CT in this comparison too.
    ev = np.load(OUT / "demosound-local.npz")["events"][r, -2:, :5, 1]
    assert np.all(ev[..., 2][ev[..., 0] > 0] == 1100)
    pos = h[r, -3:, :, :3]
    radii = np.linalg.norm(pos[:, 1:, 5:, None] - pos[:, 1:, None, :5], axis=-1)
    tspeed = np.linalg.norm(np.diff(pos[:, :, :5], axis=1), axis=-1) * 2
    emitting_side = alive[:, None, :5]
    within = radii <= 1100
    moving = (tspeed > 145)[:, :, None]
    proximity = emitting_side * np.exp(-radii.min(1) / 800)
    site = np.exp(-route[:, 0, -1, :5] / 1000)
    summary = []
    for val in [
        within.any(1),
        (within & moving).any(1),
        proximity * tspeed.max(1)[:, None],
        proximity * (route[:, 0, -2, :5] - route[:, 0, -1, :5])[:, None].clip(-250, 250),
    ]:
        value = val * emitting_side
        summary.extend([value.sum(2), (value * site[:, None]).sum(2)])
    context = np.stack(summary, axis=-1)[i, j]
    forms["running"] = np.c_[forms["no_step"], context]
    forms["plus_steps"] = np.c_[forms["running"], a[:, :2]]
    forms["other_steps"] = np.c_[forms["running"], recent[i, peer[i, j], :2]]
    forms["geometry"] = np.c_[team, context]
    forms["geometry_wrong"] = np.c_[forms["wrong"], context]
    forms["geometry_lag"] = np.c_[forms["lag"], context]
    forms["geometry_no_gun"] = np.c_[forms["no_gun"], context]
    forms["geometry_no_view"] = np.c_[forms["no_view"], context]
    room = current[i, 0, j] >= 300
    # Everything below is for the motion outcome or the later win forecast.
    key = ["series", "demo", "round", "seconds"]
    index = pd.MultiIndex.from_frame(d[key])
    later = d.iloc[r][key].copy()
    later.seconds += 5
    b = index.get_indexer(pd.MultiIndex.from_frame(later))
    present = b >= 0
    np.testing.assert_array_equal(h[b[present], -11], x[present])
    missing = ~present & (round_limits(d)[r] >= 320)
    b = np.where(present, b, r)
    survives = live[b, 5:] & present[:, None]
    assert not (survives & ~ct).any()
    direct = dist[r[:, None], order, -1, 5:, 1] - dist[b[:, None], order, -1, 5:, 1]
    path = current - dist[b[:, None], order, -1, 5:, 0]
    valid = (nav[r[:, None], order, -1, 5:] & nav[b[:, None], order, -1, 5:]).all(1)
    progress = np.where(valid[:, None], path, direct)
    displacement = np.linalg.norm(x[:, 5:, :3] - h[b, -1, 5:, :3], axis=2)
    jump = (abs(progress) > np.minimum(1600, 2 * displacement + 100)[:, None]).any(1)
    rel = progress[:, 0] - progress[:, 1]
    y = (progress[:, 0] >= 300) & (rel >= 350) & (displacement >= 300) & survives & ~jump
    motion = dict(
        r=r[i],
        y=y[i, j],
        room=room,
        forms=forms,
        scopes=dict(
            all=i >= 0,
            room=room,
            quiet_room=room & (a[:, 2] == 0) & (a[:, 4] == 0) & (a[:, 6] == 0),
            start=start[i, j],
            far=far[i, j],
            slow_far=start[i, j] & far[i, j],
            survivors=survives[i, j],
            covered=~missing[i],
            quiet=(a[:, 2] == 0) & (a[:, 4] == 0) & (a[:, 6] == 0),
            late=clock[i] >= 65,
        ),
        exposures=dict(step=a[:, 0] > 0, site_step=a[:, 1] >= 0.35, gun=a[:, 2] >= 0.3, sight=a[:, 4] > 0),
        missing=missing[i],
    )
    # At this second decision clock, compare prior cues, motion and same-player
    # interactions to the re-estimated baseline on exactly the same windows.
    keep = present & pre[b]
    anchor = b[keep]
    window, states, _, _ = pressure_design(d, h)
    loc = np.searchsorted(window, anchor)
    np.testing.assert_array_equal(window[loc], anchor)
    state = states["pressure"][loc]
    now = reach[:, 0]
    active = survives & ~jump
    close = progress[:, 0].clip(-900, 900) * active / 900
    swing = rel.clip(-1400, 1400) * active / 1400

    def total_ct(v):
        return (v * ct).sum(1)

    path_summary = np.c_[
        strength.max(1),
        field,
        total_ct(start),
        total_ct(far),
        total_ct(close),
        total_ct(close * now),
        total_ct(swing),
        total_ct(swing * far),
        total_ct(y),
        total_ct(y * far),
        total_ct(y * start),
        total_ct(face),
    ]
    path_form = np.c_[state, path_summary[keep]]
    team_form = np.c_[path_form, total[keep], older[keep]]

    def assign(c):
        return np.column_stack([total_ct(z * w)[keep] for z in np.moveaxis(c, -1, 0) for w in (close, y)])

    wins = dict(
        state=state,
        path=path_form,
        team=team_form,
        actual=np.c_[team_form, assign(recent)],
        wrong=np.c_[team_form, assign(recent[q[:, None], peer])],
        lag=np.c_[team_form, assign(early)],
    )
    win = dict(
        r=anchor,
        y=d.win.to_numpy(int)[anchor],
        forms=wins,
        scopes=dict(
            all=anchor >= 0, late=clock[keep] >= 65, shifted=y[keep].any(1), intact=(survives[keep] == ct[keep]).all(1)
        ),
        missing=np.zeros(len(anchor), bool),
    )
    return motion, win


def audit(d, task, z, split, pred, rows):
    pairs = [("actual", "team"), ("actual", "wrong"), ("actual", "lag")]
    if task == "rotation":
        pairs.extend(
            [
                ("plus_steps", k)
                for k in ("geometry", "geometry_wrong", "geometry_lag", "geometry_no_gun", "geometry_no_view")
            ]
        )
        pairs.extend([("plus_steps", "running"), ("plus_steps", "other_steps"), ("running", "no_step")])
        pairs += [("team", "move"), ("actual", "move")] + [("actual", k) for k in pred if k.startswith("no_")]
    else:
        pairs += [("path", "state"), ("team", "path"), ("actual", "state")]
    for scope, m in z["scopes"].items():
        mask = m & np.isfinite(pred["actual"])
        r = z["r"][mask]
        y = z["y"][mask].astype(float)
        p = {k: v[mask] for k, v in pred.items()}
        stats = bootstrap(d, r)
        loss = {k: (v - y) ** 2 for k, v in p.items()}
        rank = {}
        if task == "rotation":
            # Credit tied top forecasts fractionally. A unique CT in a
            # subset gives no ranking test, so report contested only.
            assert np.all(np.diff(r) >= 0)
            ix, begin, g = np.unique(r, return_inverse=True, return_index=True)
            contested = (np.maximum.reduceat(y, begin) > 0) & (np.minimum.reduceat(y, begin) == 0)
            compare = bootstrap(d, ix[contested])
            for k, v in p.items():
                selected = v == np.maximum.reduceat(v, begin)[g]
                rank[k] = (np.bincount(g, weights=selected * y) / np.bincount(g, weights=selected))[contested]
        if task == "rotation" and scope in ("all", "survivors", "start", "quiet", "room", "quiet_room", "slow_far"):
            # Equal anchor contrasts for cue-positive versus cue-negative
            # teammates, restricted to snapshots with both. Look for a
            # residual gap even after the movement and squad baseline.
            for cue, flag in z["exposures"].items():
                if scope.startswith("quiet") and cue in ("sight", "gun"):
                    continue
                yes = flag[mask]
                a = np.bincount(g, weights=yes)
                b = np.bincount(g, weights=~yes)
                both = (a * b) > 0
                if both.sum() < 20:
                    continue

                def contrast(v, g=g, yes=yes, a=a, b=b, both=both):
                    high = np.bincount(g, weights=yes * v)[both] / a[both]
                    low = np.bincount(g, weights=(~yes) * v)[both] / b[both]
                    return high, low

                high, low = contrast(y)
                for ref in ["team", "running", "plus_steps"] if cue == "step" else ["team"]:
                    high_p, low_p = contrast(p[ref])
                    delta = bootstrap(d, ix[both])(high - low - high_p + low_p)
                    rows.append(
                        dict(
                            task="contrast",
                            scope=scope,
                            model=cue,
                            ref=ref,
                            split=split,
                            anchors=both.sum(),
                            rate=high.mean(),
                            other=low.mean(),
                            forecast=high_p.mean(),
                            other_forecast=low_p.mean(),
                            residual=delta["gain"],
                            low=delta["low"],
                            high=delta["high"],
                        )
                    )
        for key, ref in pairs:
            if (
                scope not in ("all", "quiet_room", "slow_far")
                and task == "rotation"
                and ref not in ("team", "running", "geometry", "wrong", "geometry_wrong")
            ):
                continue
            v = p[key]
            detail = {}
            if rank:
                delta = compare(rank[key] - rank[ref])
                detail = dict(
                    contested=len(rank[key]),
                    top=rank[key].mean(),
                    top_gain=delta["gain"],
                    top_low=delta["low"],
                    top_high=delta["high"],
                )
            bins = (v * 10).astype(int)
            ece = np.abs(np.bincount(bins, weights=y - v)).sum() / len(y)
            slope = ((v - v.mean()) @ (y - y.mean())) / (len(y) * v.var())
            rows.append(
                dict(
                    task=task,
                    split=split,
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=len(y),
                    anchors=len(np.unique(r)),
                    missing=z["missing"][mask].sum(),
                    rate=y.mean(),
                    forecast=v.mean(),
                    ece=ece,
                    slope=slope,
                    brier=loss[key].mean(),
                    baseline=loss[ref].mean(),
                    **stats(loss[ref] - loss[key]),
                    **detail,
                )
            )


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    movement, win = build(d, h)
    rows = []
    for task, z in (("win", win), ("rotation", movement)):
        y, r, forms = z["y"], z["r"], z["forms"]
        assert all(np.isfinite(x).all() for x in forms.values())
        print(task, len(r), y.mean(), z["missing"].sum(), flush=True)
        for split in ("teams", "maps", "extra"):
            test = (r >= n) == (split == "extra")
            pred = {k: np.full(len(y), np.nan) for k in forms}
            for a, b in sets(d, n, r, split):
                if task == "rotation":
                    room = z["room"]
                    assert not y[~room].any()
                    for values in pred.values():
                        values[b & ~room] = 0
                    a, b = a & room, b & room
                for k, x in forms.items():
                    sc = StandardScaler()
                    train = sc.fit_transform(x[a]).clip(-6, 6)
                    model = LogisticRegression(C=0.003 if task == "win" else 0.02, tol=1e-4, max_iter=100)
                    model.fit(train, y[a])
                    assert model.n_iter_.max() < 100 and np.isnan(pred[k][b]).all()
                    pred[k][b] = model.predict_proba(sc.transform(x[b]).clip(-6, 6))[:, 1]
            assert all(np.array_equal(np.isfinite(v), test) for v in pred.values())
            audit(d, task, z, split, pred, rows)
            out = pd.DataFrame(rows)
            print(
                out[(out.task == task) & (out.split == split) & (out.scope == "all")][
                    ["model", "ref", "brier", "gain", "low", "high"]
                ]
                .round(7)
                .to_string(index=False),
                flush=True,
            )
    out.to_csv(OUT / "leanreply.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
