"""Visible-target timing with player-limited telemetry. Development only.

Reuse Yarn's injury landmarks 0..64 ticks in steps of 8. The focal helper is
alive, quiet and unhurt since impact. Landmarks overlap. Opponent geometry
enters through estimated sight with map, angle, scope, smoke and flash
filters. Pick the smallest angle from gaze to an estimated head or torso.
This cannot establish pixel visibility, actual perception or communication.
Match target slots across observed frames for tracking. No opponent IDs in x.
True damage source enters labels and retrospective diagnostics only.

Local x in Yarn order has six blocks. Columns 0:14 describe current estimated
contacts, 14:22 previous geometry, 22:36 tracking the same visible actor
including angular lead, 36:44 shared potential sight and friendly shots,
44:50 gaze toward previously visible locations without testing hidden state.
Missing observations have zero features. Existing export checked for equality.

First firing before gun injury or death within 128 ticks or round end is split
into instant (1..8), soon (9..32) and slow (33..128). Counter means firearm
damage to the original attacker before own gun injury or death. Deal allows
any opposing target. Gains are reductions in Brier. Series intervals are
exploratory, pointwise and conditional on the held fits. First screen and
threshold call summaries take one per round. Budget comparisons select
held thresholds retrospectively using scores only to compare equal volumes.

Mechanism refits use screen-positive rows. Stale facing and extrapolated
facing keep present geometry. Compare shared sight with generic teammate
sight and the injured ally with another teammate where available. Tracking
refits require the selected actor also observed eight ticks ago. Matched
descriptive comparisons contrast a single shared vs distinct target within
series and side. Stricter subsets add demo and geometry controls. These
contrasts can reflect target identity rather than coordinated behavior.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

AGES = np.arange(-16, 65, 8)


def masks(d, z):
    with np.load(OUT / "yarnview-screen-local.npz") as f:
        ep = f["ep"]
        expected = f["on"]
    path = OUT / "zephyrview-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(f["ep"], ep)
            visible = f["visible"]
    else:
        visible = np.zeros((len(AGES), len(ep), 10, 10), bool)
        # Split map ray calls for bounded peak RAM.
        for start in (0, 6):
            a, b = np.where(AGES[start : start + 6, None] < z["remaining"][ep])
            a += start
            e = ep[b]
            pose = z["x"][e, np.searchsorted(z["off"], AGES[a])]
            meta = d.iloc[z["r"][e]].reset_index(drop=True)
            clock = (z["tick"][e] + AGES[a] - z["start"][e]) / 64
            wall, smoke = rays(meta, pose, clock)
            side = np.arange(10) // 5
            view = frame(pose, pose[:, :, 10] > 0)[1]
            visible[a, b] = view & wall & ~smoke & (side[:, None] != side) & (pose[:, :, 14, None] <= 0)
        np.savez_compressed(path, visible=visible, ep=ep)
    np.testing.assert_array_equal(expected, visible[1:].any(-1))
    return ep, visible


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.0e-6)


def gaze(p):
    a, b = np.deg2rad(p[:, 3:5]).T
    return np.column_stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)))


def eye(p):
    out = p[:, :3].copy()
    out[:, 2] += 64 - 18 * p[:, 11]
    return out


def torso(p):
    out = p[:, :3].copy()
    out[:, 2] += 45 - 14 * p[:, 11]
    return out


def angle(a, b):
    return np.rad2deg(np.arccos((unit(a) * unit(b)).sum(-1).clip(-1, 1)))


def geometry(z, e, i, n, show):
    # Form relative vectors only for potentially seen opposing players.
    row, slot = np.where(show)
    pose = z["x"][e, np.searchsorted(z["off"], AGES[n]), i]
    target = z["x"][e[row], np.searchsorted(z["off"], AGES[n[row]]), slot]
    point = torso(target) - eye(pose[row])
    head = eye(target) - eye(pose[row])
    ray = gaze(pose[row])
    err = angle(ray, point)
    h = angle(ray, head)
    score = np.minimum(err, h)
    # If a pair has identical errors, prefer the nearer visible body.
    order = np.lexsort((np.linalg.norm(point, axis=1), score, row))
    unique, j = np.unique(row[order], return_index=True)
    pick = order[j]
    chosen = np.full(len(i), -1)
    chosen[unique] = slot[pick]
    distance = np.linalg.norm(point[pick], axis=1)
    error = score[pick]
    side = np.deg2rad(pose[unique, 3])
    right = np.c_[-np.sin(side), np.cos(side), np.zeros(len(side))]
    horiz = (unit(point[pick]) * right).sum(1)
    dz = unit(point[pick])[:, 2] - ray[pick, 2]
    cross = distance * np.sin(np.deg2rad(error))
    g = np.zeros((len(i), 14), np.float32)
    g[unique] = np.c_[
        show[unique].sum(1) / 5,
        error / 70,
        np.exp(-error / 4),
        np.exp(-error / 16),
        error < 3,
        error < 10,
        err[pick] / 70,
        h[pick] / 70,
        np.exp(-distance / 800),
        np.exp(-cross / 16),
        np.exp(-cross / 80),
        horiz,
        dz,
        h[pick] < err[pick],
    ]
    return np.clip(g, -1, 1), chosen, pose


def features(t, z, ep, visible):
    e, i, j = t["e"], t["i"], t["j"]
    idx = np.searchsorted(ep, e)
    np.testing.assert_array_equal(ep[idx], e)
    n = np.searchsorted(AGES, t["age"])
    shown = [visible[n - a, idx, i] for a in range(3)]
    for q, k in enumerate(("seen", "prev_seen", "older_seen")):
        np.testing.assert_array_equal(shown[q].any(1), t[k])
    (front, target, pose), (before, previous, old), (older, early, prior) = [
        geometry(z, e, i, n - a, shown[a]) for a in range(3)
    ]
    use = target >= 0
    row = np.arange(len(i))
    same = use & shown[1][row, target]
    again = same & shown[2][row, target]

    # All tracking endpoints refer to the same currently visible
    # opponent. No interpolation across an unobserved frame.
    def track(a, valid, p):
        k = np.flatnonzero(valid)
        foe = target[k]
        then = torso(z["x"][e[k], np.searchsorted(z["off"], AGES[n[k] - a]), foe])
        now = torso(z["x"][e[k], np.searchsorted(z["off"], AGES[n[k]]), foe])
        ori = eye(pose[k])
        direct = gaze(pose[k])
        earlier = gaze(p[k])
        change = (now - then) / a
        current = angle(direct, now - ori)
        last = angle(earlier, then - eye(p[k]))
        gain = (last - current) / a
        turn = (angle(earlier, now - ori) - current) / a
        slide = (angle(direct, then - ori) - current) / a
        motion = angle(now - ori, then - ori) / a
        speed = np.linalg.norm(change, axis=1)
        lead = angle(direct, now + change - ori)
        result = np.zeros((len(i), 14), np.float32)
        result[k] = np.c_[
            np.ones(len(k)),
            foe == previous[k],
            again[k],
            np.exp(-last / 8),
            gain / 30,
            turn / 30,
            slide / 30,
            motion / 15,
            speed / 36,
            speed < 6,
            (change * unit(now - ori)).sum(1) / 36,
            np.exp(-lead / 8),
            np.exp(-current / 6),
            np.exp(-current / 6) * (gain > 0),
        ]
        return result.clip(-1, 1)

    linked = track(1, same, old)
    lag = track(2, again, prior)

    # Strictly one frame back. Use a different visible target if
    # the nearest one changed, as a no-association control.
    def memory(cur, last, k0, p0, p1):
        k = np.flatnonzero(last >= 0)
        then = torso(z["x"][e[k], np.searchsorted(z["off"], AGES[n[k] - k0]), last[k]])
        rel = then - eye(p0[k])
        angle_now = angle(gaze(p0[k]), rel)
        plus = angle(gaze(p1[k]), rel) - angle_now
        lost = cur[k] < 0
        f = np.zeros((len(i), 6), np.float32)
        f[k] = np.c_[
            np.exp(-angle_now / 8), plus / 30, lost * np.exp(-angle_now / 8), lost * plus / 30, angle_now < 5, plus > 2
        ]
        return np.clip(f, -1, 1)

    glimpse = memory(target, previous, 1, pose, old)
    prior_glimpse = memory(target, early, 2, pose, prior)
    # Shared observations and friendly fire only. No contact ID
    # leaves the construction step or enters a predictor.
    with np.load(OUT / "wakeview-signals-local.npz") as signals:
        np.testing.assert_array_equal(signals["ep"], ep)
        shots = signals["shots"]

    def help_at(a):
        k = np.flatnonzero(use)
        active = visible[n[k] - a, idx[k], :, target[k]]
        friend = (np.arange(10) // 5 == i[k, None] // 5) & (np.arange(10) != i[k, None])
        support = friend & active
        firing = shots[idx[k], :, n[k] + 1 - a] > 0
        this = visible[n[k] - a, idx[k], i[k], target[k]]
        victim = support[np.arange(len(k)), j[k]]
        any_peer = support.any(1)
        joined = (support & firing).any(1)
        m = np.zeros((len(i), 8), np.float32)
        m[k] = (
            np.c_[
                victim,
                any_peer,
                support.sum(1) / 4,
                joined,
                victim & firing[np.arange(len(k)), j[k]],
                any_peer * front[k, 2],
                joined * front[k, 2],
                joined & victim,
            ]
            * this[:, None]
        )
        return m

    team = help_at(0)
    old_team = help_at(1)
    basis = [front, before[:, [0, 1, 2, 3, 4, 8, 9, 10]], linked, team, glimpse]
    x = np.column_stack(basis)
    assert x.shape == (len(i), 50) and np.isfinite(x).all()
    assert np.all(x[~use & ~(previous >= 0)] == 0)
    return x, dict(lag=lag, prior_glimpse=prior_glimpse, old_team=old_team, older=older, prior=before)


def load():
    d = development()[0]
    with np.load(OUT / "yarnview-local.npz") as f:
        t = {k: f[k] for k in ("r", "e", "i", "j", "k", "age", "seen", "prev_seen", "older_seen")}
    z = read()
    ep, visible = masks(d, z)
    x, controls = features(t, z, ep, visible)
    return d, t, x, controls


def export(t, x):
    np.savez_compressed(OUT / "zephyrview-local.npz", **{k: t[k] for k in ("r", "e", "i", "j", "age", "k")}, x=x)


def setup():
    from yarnview16 import arrays, labels, records

    d, t, x, c = load()
    if not (OUT / "zephyrview-local.npz").exists():
        export(t, x)
    with np.load(OUT / "zephyrview-local.npz") as old:
        np.testing.assert_array_equal(x, old["x"])
    a, u, h, spec = arrays(*records())
    for k, v in t.items():
        np.testing.assert_array_equal(v, a[k])
    y = labels(a, u)
    y["win"] = d.win.to_numpy()[a["r"]] == (a["i"] < 5)
    y["live_counter"] = y["counter"] & (u["death"] > a["age"] + 128)
    y["flash_free"] = ~a["flash"]
    return d, a, u, y, h[:, spec["duration"]], x, c


def design(h, x, c):
    # Preserve aim bin width in the stale control, current geometry
    # unavailable to that model. Other blocks are incremental.
    start = h.shape[1]
    blocks = dict(
        estimate=x,
        prior=c["prior"],
        older=c["older"],
        lag=c["lag"],
        old_team=c["old_team"],
        prior_glimpse=c["prior_glimpse"],
    )
    columns = {}
    for key, block in blocks.items():
        columns[key] = np.arange(start, start + block.shape[1])
        start += block.shape[1]
    base = np.arange(h.shape[1])
    z = columns["estimate"]
    geom = np.r_[base, z[:14]]
    previous = np.r_[geom, z[14:22]]
    track = np.r_[previous, z[22:36]]
    share = np.r_[track, z[36:44]]
    forms = dict(
        base=base,
        prior=np.r_[base, columns["prior"]],
        view=geom,
        old=np.r_[geom, columns["older"][[0, 1, 2, 3, 4, 8, 9, 10]]],
        history=previous,
        track=track,
        lag=np.r_[previous, columns["lag"]],
        team=share,
        old_team=np.r_[track, columns["old_team"]],
        extra=np.r_[share, z[44:]],
        old_glimpse=np.r_[share, columns["prior_glimpse"]],
    )
    return np.column_stack([h, *blocks.values()]), forms


def scores(d, t, u, y, h, x, c, rows):
    from bayview16 import fit
    from rotateroute16 import bootstrap
    from wakeview16 import take

    r = t["r"]
    mat, spec = design(h, x, c)
    probs = fit(d, r, mat, np.column_stack(list(y.values())), spec)
    p = {k: dict(zip(y, v.T, strict=True)) for k, v in probs.items()}
    with np.load(OUT / "yarnview-local.npz") as z:
        for k in ["instant", "soon", "first", "counter"]:
            np.testing.assert_allclose(z["run_" + k], p["base"][k], atol=1e-8)
    first = take(t, t["seen"], np.zeros(len(r)))
    marker = np.zeros(len(r), bool)
    marker[first] = True
    seen = t["seen"]
    masks = dict(
        all=r >= 0,
        seen=seen,
        first=marker,
        new=t["opened"],
        held=seen & t["prev_seen"],
        lost=~seen & t["prev_seen"],
        same=x[:, 22] > 0,
        same_three=x[:, 24] > 0,
    )
    pairs = [
        ("view", "base"),
        ("view", "prior"),
        ("history", "view"),
        ("history", "old"),
        ("track", "history"),
        ("track", "lag"),
        ("team", "track"),
        ("team", "old_team"),
        ("extra", "team"),
        ("extra", "old_glimpse"),
        ("extra", "base"),
    ]
    for group, mask in masks.items():
        ci = bootstrap(d, r[mask])
        for key in (
            "instant",
            "soon",
            "first",
            "slow",
            "counter",
            "caught",
            "safe",
            "live_counter",
            "death_risk",
            "win",
        ):
            if group not in ("all", "seen", "first") and key not in ("instant", "soon", "first", "counter"):
                continue
            for model, ref in pairs:
                if group == "lost" and model != "extra":
                    continue
                if group in ("new", "first") and (model, ref) not in [
                    ("extra", "base"),
                    ("view", "base"),
                    ("team", "track"),
                ]:
                    continue
                if group in ("same", "same_three") and model not in ("track", "extra"):
                    continue
                truth = y[key][mask]
                score = p[model][key][mask]
                v = (truth - score) ** 2
                w = (truth - p[ref][key][mask]) ** 2
                rows.append(
                    dict(
                        scope=group,
                        model=model,
                        ref=ref,
                        target=key,
                        n=len(v),
                        brier=v.mean(),
                        baseline=w.mean(),
                        rate=truth.mean(),
                        estimate=score.mean(),
                        **ci(w - v),
                    )
                )
    return p


def alerts(d, t, u, y, p, rows):
    from rotateroute16 import bootstrap
    from wakeview16 import take

    r = t["r"]
    for model in ["base", "extra"]:
        for key, cuts in dict(
            instant=[0.3, 0.4, 0.5, 0.6],
            soon=[0.3, 0.4, 0.5],
            counter=[0.25, 0.35, 0.45],
            first=[0.65, 0.8, 0.9],
            slow=[0.25, 0.3],
            safe=[0.35, 0.45],
            live_counter=[0.15, 0.2],
        ).items():
            for cut in cuts:
                score = p[model][key]
                k = take(t, (score >= cut) & t["seen"], score)
                if len(k) < 20:
                    continue
                a = k[y[key][k]]
                if not len(a):
                    continue
                when = "answer" if key in ("counter", "live_counter") else "fire"
                lead = (u[when][a] - t["age"][a]) / 64
                rows.append(
                    dict(
                        scope="call",
                        model=model,
                        ref="calibration",
                        target=key,
                        cut=cut,
                        n=len(k),
                        observed=len(a),
                        false=len(k) - len(a),
                        rate=len(a) / len(k),
                        estimate=score[k].mean(),
                        lead=np.median(lead),
                        **{a: b[k].sum() for a, b in y.items() if a != "flash_free"},
                        **bootstrap(d, r[k])(y[key][k] - score[k]),
                    )
                )


def run():
    d, t, u, y, h, x, c = setup()
    rows = []
    p = scores(d, t, u, y, h, x, c, rows)
    alerts(d, t, u, y, p, rows)
    study(d, t, u, y, h, x, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "zephyrview.csv", index=False, float_format="%.9g")
    np.savez_compressed(OUT / "zephyrview-pred-local.npz", **p["extra"])


def study(d, t, u, y, h, x, p, rows):
    """Mechanism controls restricted to currently visible opportunities."""
    from bayview16 import fit
    from rotateroute16 import bootstrap
    from wakeview16 import take

    use = t["seen"]
    sub = np.flatnonzero(use)
    r, e, i, j, age = [t[key][sub] for key in ["r", "e", "i", "j", "age"]]
    z = read()
    ep, v = masks(d, z)
    b = np.searchsorted(ep, e)
    n = np.searchsorted(AGES, age)
    now = v[n, b]
    ix = np.arange(len(i))
    shown = now[ix, i]
    _, target, pose = geometry(z, e, i, n, shown)
    assert (target >= 0).all()
    partner = (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None])
    common = now[ix, :, target] & partner
    any_view = now.any(2) & partner
    with np.load(OUT / "wakeview-signals-local.npz") as f:
        gun = f["shots"][b, :, n + 1] > 0
    own = z["x"][e, np.searchsorted(z["off"], age), i]
    np.testing.assert_array_equal(own, pose)
    old = z["x"][e, np.searchsorted(z["off"], age - 8), i]
    actor = z["x"][e, np.searchsorted(z["off"], age), target]
    head = eye(actor) - eye(own)
    body = torso(actor) - eye(own)
    extrapolate = own.copy()
    extrapolate[:, 3:5] += own[:, 3:5] - old[:, 3:5]

    def accuracy(direction):
        aim = gaze(direction)
        err = np.minimum(angle(aim, body), angle(aim, head))
        return np.c_[np.exp(-err / 4), np.exp(-err / 16), err <= 2, err <= 5, err <= 10, err / 90]

    obs = x[sub]
    np.testing.assert_allclose(accuracy(own)[:, 0], obs[:, 2], atol=0.0001)
    # This role swap preserves the set of firing and tracking helpers.
    # Change only which teammate is treated as the injured ally.
    available = (z["x"][e, 5, :, 5] > 0) & partner
    order = (j[:, None] + np.arange(1, 6)) % 5 + 5 * (j[:, None] // 5)
    alt = order[ix, available[ix[:, None], order].argmax(1)]
    assert available[ix, alt].all()

    def shared(group):
        return np.c_[
            group.any(1),
            group.sum(1) / 4,
            (group & gun).any(1),
            group.any(1) * obs[:, 2],
            (group & gun).any(1) * obs[:, 2],
        ]

    def focal(k):
        return np.c_[any_view[ix, k], common[ix, k], gun[ix, k], common[ix, k] & gun[ix, k]]

    state = h[sub]
    add = dict(
        distance=obs[:, [0, 8]],
        actual=accuracy(own),
        stale=accuracy(old),
        extrapolate=accuracy(extrapolate),
        geometry=obs[:, :36],
        team=shared(any_view),
        matched=shared(common),
        injured=focal(j),
        peer=focal(alt),
    )
    forms = {"base": np.arange(state.shape[1])}
    parent = dict(
        distance="base",
        actual="distance",
        stale="distance",
        extrapolate="distance",
        geometry="base",
        team="geometry",
        matched="team",
        injured="matched",
        peer="matched",
    )
    for key, block in add.items():
        forms[key] = np.r_[forms[parent[key]], state.shape[1] : state.shape[1] + block.shape[1]]
        state = np.column_stack([state, block])
    keys = ["instant", "soon", "counter", "safe", "death_risk", "win", "deal", "live_counter"]
    q = fit(d, r, state, np.column_stack([y[k][use] for k in keys]), forms)
    only = take(t, use, np.zeros(len(use)))
    for scope, mask in dict(seen=r >= 0, first=np.isin(sub, only), single=shown.sum(1) == 1, multi=alt != j).items():
        ci = bootstrap(d, r[mask])
        for m, ref in [
            ("actual", "distance"),
            ("actual", "stale"),
            ("actual", "extrapolate"),
            ("matched", "team"),
            ("injured", "matched"),
            ("injured", "peer"),
        ]:
            for idx, key in enumerate(keys):
                if scope != "seen" and key not in ("instant", "counter"):
                    continue
                a = (q[m][mask, idx] - y[key][sub[mask]]) ** 2
                brier = (q[ref][mask, idx] - y[key][sub[mask]]) ** 2
                rows.append(
                    dict(
                        scope="mechanism_" + scope,
                        model=m,
                        ref=ref,
                        target=key,
                        n=len(a),
                        brier=a.mean(),
                        baseline=brier.mean(),
                        **ci(brier - a),
                    )
                )
    compare(d, t, y, rows, sub, shown, now[ix, j], common[ix, j], z["i"][e] == target, obs, p["base"])
    dynamics(d, t, u, y, rows, obs, state[:, forms["geometry"][:-14]], sub)
    budget(d, t, u, y, p, rows)
    for scope, mask in dict(
        under_one=obs[:, 1] * 70 < 1,
        near=(obs[:, 1] * 70 >= 1) & (obs[:, 1] * 70 < 5),
        wide=obs[:, 1] * 70 >= 5,
        shared=common.any(1),
        different=~common.any(1) & any_view.any(1),
        same_injured=common[ix, j],
        other_injured=any_view[ix, j] & ~common[ix, j],
        firing=common[ix, j] & gun[ix, j],
        other_fire=common.any(1) & ~common[ix, j] & ((common & gun).any(1)),
    ).items():
        k = sub[mask]
        for target in ["instant", "soon", "counter", "win"]:
            pred = p["extra"][target][k]
            actual = y[target][k]
            rows.append(
                dict(
                    scope="state_" + scope,
                    model="extra",
                    ref="calibration",
                    target=target,
                    n=len(k),
                    observed=actual.sum(),
                    rate=actual.mean(),
                    estimate=pred.mean(),
                    **bootstrap(d, t["r"][k])(actual - pred),
                )
            )


def compare(d, t, y, rows, sub, shown, other, shared, identified, obs, baseline):
    """Match by opportunity, without conditioning on a later action."""
    from rotateroute16 import bootstrap

    single = (shown.sum(1) == 1) & (other.sum(1) == 1)
    r = t["r"][sub]
    age = t["age"][sub]
    episode = t["e"][sub] * 100 + age
    side = t["i"][sub] < 5
    series = d.series.to_numpy()[r]
    features = np.c_[
        np.log1p(t["gap"][sub]) / 2,
        t["health"][sub] / 100,
        t["ally_hp"][sub] / 100,
        t["speed"][sub],
        t["turn"][sub] / 30,
        t["step32"][sub] / 4,
        t["loud32"][sub] / 4,
        t["prev_seen"][sub],
        t["ally_shots"][sub] > 0,
        age / 32,
    ]
    # Profile branches for raw, same-series and similar exposures.
    keys = np.column_stack([series.astype(str), side.astype(str), t["ready"][sub].astype(str)])
    pairs = []
    at = np.flatnonzero(single)
    for ix in pd.DataFrame(keys[at]).groupby([0, 1, 2]).indices.values():
        a = at[ix[shared[at[ix]]]]
        b = at[ix[~shared[at[ix]]]]
        if not len(a) or not len(b):
            continue
        distance = np.linalg.norm(features[a, None, :] - features[None, b, :], axis=2)
        distance[r[a, None] == r[None, b]] = np.inf
        while distance.min() < 1.8:
            i, j = np.unravel_index(distance.argmin(), distance.shape)
            pairs.append([a[i], b[j]])
            distance[i] = np.inf
            distance[:, j] = np.inf
    a, b = np.asarray(pairs).T
    assert np.all(series[a] == series[b])
    # A tiny paired sample sharing the same injury clock.
    simultaneous = []
    for ix in pd.Series(episode[at]).groupby(episode[at]).indices.values():
        aa = at[ix[shared[at[ix]]]]
        bb = at[ix[~shared[at[ix]]]]
        if len(aa) and len(bb):
            simultaneous.append((aa[0], bb[0]))
    groups = dict(matched=(a, b), simultaneous=np.asarray(simultaneous).T)
    # Stricter alternative. Limit to one event per round before
    # matching, and account for visible distance and alignment.
    from wakeview16 import take

    valid = np.zeros(len(t["r"]), bool)
    valid[sub] = single
    first = np.isin(sub, take(t, valid, np.zeros(len(valid))))
    enhanced = np.c_[features, obs[:, 2], obs[:, 8], baseline["win"][sub] * 3]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    for name, select in [("angle", single), ("once", first)]:
        chosen = []
        keep = np.flatnonzero(select)
        for ix in pd.DataFrame(np.c_[keys[keep], demo[keep].astype(str)]).groupby([0, 1, 2, 3]).indices.values():
            a = keep[ix[shared[keep[ix]]]]
            b = keep[ix[~shared[keep[ix]]]]
            if not len(a) or not len(b):
                continue
            dist = np.linalg.norm(enhanced[a, None, :] - enhanced[None, b, :], axis=2)
            dist[r[a, None] == r[None, b]] = np.inf
            while dist.min() < 1.8:
                i, j = np.unravel_index(dist.argmin(), dist.shape)
                chosen.append([a[i], b[j]])
                dist[i] = np.inf
                dist[:, j] = np.inf
        groups[name] = np.asarray(chosen).T
    values = {
        key: y[key][sub] for key in ("instant", "first", "counter", "deal", "caught", "safe", "death_risk", "win")
    }
    values["visible_source"] = identified
    values["other_deal"] = values["deal"] & ~values["counter"]
    for name, (a, b) in groups.items():
        ci = bootstrap(d, r[a])
        for key, v in values.items():
            rows.append(
                dict(
                    scope=name,
                    target=key,
                    model="shared",
                    ref="distinct",
                    n=len(a),
                    rate=v[a].mean(),
                    baseline=v[b].mean(),
                    observed=v[a].sum(),
                    alternative=v[b].sum(),
                    **ci(v[a].astype(float) - v[b]),
                )
            )
            if key in ("win", "death_risk", "deal", "counter", "first"):
                pred = baseline[key][sub]
                residual = v.astype(float) - pred
                rows.append(
                    dict(
                        scope="residual_" + name,
                        target=key,
                        model="shared",
                        ref="distinct",
                        n=len(a),
                        rate=residual[a].mean(),
                        baseline=residual[b].mean(),
                        **ci(residual[a] - residual[b]),
                    )
                )
    for name, m in dict(shared=shared & single, distinct=~shared & single).items():
        for key, v in values.items():
            rows.append(dict(scope="only_" + name, target=key, n=m.sum(), rate=v[m].mean(), observed=v[m].sum()))


def dynamics(d, t, u, y, rows, obs, state, sub):
    from bayview16 import fit
    from rotateroute16 import bootstrap

    # On already tracked figures isolate changing aim from target
    # displacement. Keep current and previous visible geometry fixed.
    take = obs[:, 22] > 0
    ix = sub[take]
    r = t["r"][ix]
    x = obs[take, 22:36]
    center = state[take]
    baseline = np.arange(center.shape[1] + 4)
    k = center.shape[1]
    velocity = [7, 8, 9, 10, 11]
    angular = [4, 5, 6, 12, 13]
    forms = dict(
        base=baseline,
        speed=np.r_[baseline, k + np.array(velocity)],
        aim=np.r_[baseline, k + np.array(angular)],
        full=np.arange(k + 14),
    )
    keys = ["instant", "counter", "caught", "first", "slow", "safe", "deal", "win"]
    pred = fit(d, r, np.c_[center, x], np.column_stack([y[v][ix] for v in keys]), forms)
    ci = bootstrap(d, r)
    for number, key in enumerate(keys):
        truth = y[key][ix]
        for model, ref in [("speed", "base"), ("aim", "base"), ("full", "speed"), ("full", "aim")]:
            v = (pred[model][:, number] - truth) ** 2
            w = (pred[ref][:, number] - truth) ** 2
            rows.append(
                dict(
                    scope="tracking",
                    target=key,
                    model=model,
                    ref=ref,
                    n=len(ix),
                    rate=truth.mean(),
                    brier=v.mean(),
                    baseline=w.mean(),
                    **ci(w - v),
                )
            )


def budget(d, t, u, y, p, rows):
    from rotateroute16 import bootstrap
    from wakeview16 import take

    # Thresholds use the order statistics of unlabelled held scores.
    # Retrospective volume-matched comparisons only.
    r = t["r"]
    mask = t["seen"]
    unique = np.unique(r[mask])
    ci = bootstrap(d, unique)
    for target in ("instant", "soon", "first", "counter", "safe"):
        for n in (300, 600, 900):
            correct = {}
            for model in ("extra", "base"):
                score = p[model][target]
                mx = np.full(r.max() + 1, -np.inf)
                np.maximum.at(mx, r[mask], score[mask])
                cut = np.sort(mx[unique])[-n]
                calls = take(t, mask & (score >= cut), score)
                if len(calls) != n:
                    continue
                fired = calls[y[target][calls]]
                valid = np.isin(unique, r[fired]).astype(float)
                correct[model] = valid
                time = u["answer" if target == "counter" else "fire"] - t["age"]
                rows.append(
                    dict(
                        scope="budget",
                        target=target,
                        model=model,
                        n=n,
                        cut=cut,
                        rate=len(fired) / n,
                        observed=len(fired),
                        false=n - len(fired),
                        estimate=score[calls].mean(),
                        lead=np.median(time[fired]) / 64 if len(fired) else np.nan,
                    )
                )
            if len(correct) == 2:
                delta = (correct["extra"] - correct["base"]) * len(unique) / n
                rows.append(
                    dict(
                        scope="capture",
                        target=target,
                        model="extra",
                        ref="base",
                        n=n,
                        observed=correct["extra"].sum(),
                        alternative=correct["base"].sum(),
                        **ci(delta),
                    )
                )


if __name__ == "__main__":
    run()
