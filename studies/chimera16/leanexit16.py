"""Potential CT interception on late preplant paths in development replays.

Use snapshots where each side has 1-3 survivors. For each T and both
radar sites, follow a shortest route on directed map navigation areas.
Sample up to four centers within 850 units, freezing CT poses and current
smokes at the forecast clock. Remaining flash estimates and readiness are
also frozen. No realized route or future position selects a waypoint.
A ray is a potential opportunity, never a claim about what anyone saw.
Shot and step indicators use the last 128 ticks including the current
tick. No player receipt or sound propagation is inferred. Pair task uses
CT damage to that T within 192 ticks, irrespective of intervening combat.
Pair call gain is live minus comparator precision on identical rounds.
All other gains are reference minus model Brier. Activity_gain is the
row's loss minus the true activity model's loss. Except benchmark (series
bootstrap), intervals resample events. Estimates are exploratory.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from gapfresh16 import rotate
from gapradar16 import sites
from history16 import DEST, OUT, development, load_forecasts
from pairpaths16 import graph
from perception16 import frame
from presscover16 import intervals
from presswin16 import design as baseline
from recoverfield16 import rays
from scipy.sparse.csgraph import dijkstra
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LIMITS = np.array([125.0, 300.0, 550.0, 850.0])


def project(d, x, nav):
    """Use the farthest path center within each limit. Skip snap failures.

    The first segment is the distance to the current nav center. Movement
    must progress at least one graph edge. For an exhausted route hold the
    endpoint, and for a bad snap or absent path hold the observed position.
    """
    out = np.broadcast_to(x[:, None, None, :, :], (len(x), 2, len(LIMITS), 10, x.shape[-1])).copy()
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    for m, ix in d.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        err, node = tree.query(x[ix, :5, :3])
        for s, roots in enumerate(sites(m, tree.data, meta["de_" + m])):
            dist, nxt, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
            valid = (err < 180) & np.isfinite(dist[node]) & (x[ix, :5, 5] > 0)
            np.testing.assert_array_equal(valid, nav[ix, s, :5])
            i, k = np.where(valid)
            start = node[i, k]
            cost = err[i, k].copy()
            where = start.copy()
            for q, limit in enumerate(LIMITS):
                for _ in range(len(tree.data)):
                    target = nxt[where]
                    step = dist[where] - dist[target.clip(min=0)]
                    ok = (target >= 0) & (cost + step <= limit)
                    if not ok.any():
                        break
                    assert (step[ok] >= -1.0e-4).all()
                    cost[ok] += step[ok]
                    where[ok] = target[ok]
                else:
                    raise ValueError("cycle in shortest route")
                moved = where != start
                out[ix[i[moved]], s, q, k[moved], :3] = tree.data[where[moved]]
    offset = np.linalg.norm(out[..., :3] - x[:, None, None, :, :3], axis=4)
    assert (offset <= LIMITS[None, None, :, None] + 0.01).all()
    assert not offset[..., 5:].any()
    return out


def exposure(d, h, r, path, x):
    """Project a hypothetical T into a stationary CT's sight cone.

    Match a smoke-free head or torso ray with orientation, an approximate
    scope mask, no remaining flash report and a loaded-gun proxy.
    """
    n = len(r)
    poses = np.concatenate([x[:, None], path.reshape(n, -1, *x.shape[1:])], axis=1)
    count = poses.shape[1]
    index = np.repeat(r, count)
    stacked = poses.reshape(-1, *x.shape[1:])
    meta = d.iloc[index].reset_index(drop=True)
    wall, smoke = rays(meta, stacked, meta.seconds.to_numpy())
    live = x[..., 5] > 0
    valid = live[:, 5:, None] & live[:, None, :5]
    near = np.exp(-np.linalg.norm(stacked[:, 5:, None, :3] - stacked[:, None, :5, :3], axis=3) / 1000)
    clip = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    ready = (clip[..., 0] >= 4) & (clip[..., 1] > 0) & (clip[..., 2] == 0)
    flash = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1]
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")
    scope = obs[index, -1, :, 2] > 0
    live_ct = valid.repeat(count, axis=0)
    clear = wall[:, 5:, :5] & ~smoke[:, 5:, :5] & live_ct
    arm = (0.3 + 0.7 * ready[:, 5:]) * (flash[:, 5:] <= 0)
    capability = arm.repeat(count, axis=0)[:, :, None]
    peer = rotate(live)
    row = np.arange(n)[:, None]
    actual = x[:, :, 3:5]
    past = h[r, -3, :, 3:5]
    modes = dict(live=actual, old=past, peer=actual[row, peer])
    scores = {}
    for name, angles in modes.items():
        fake = stacked.copy()
        fake[..., 3:5] = angles.repeat(count, axis=0)
        angle = degrees(fake)[:, 5:, :5]
        cone = frame(fake, scope)[1][:, 5:, :5]
        aim = np.exp(-angle / 16)
        opportunity = clear * near * capability * aim * cone
        scores[name] = opportunity
        scores[name + "_hard"] = (clear & cone) * (angle < 15) * (capability > 0.99)
        if name == "live":
            scores.update(
                geometry=clear * near,
                dry=wall[:, 5:, :5] * live_ct * near * aim * cone,
                locked=(clear & cone) * (angle < 15) * (capability > 0.99),
            )
    return {k: v.reshape(n, count, 5, 5) for k, v in scores.items()}


def inputs(d, h):
    pre, _, features = baseline(d, h)
    live = h[:, -1, :, 5] > 0
    n_live = live.reshape(len(d), 2, 5).sum(2)
    r = np.flatnonzero(pre & (n_live.max(1) <= 3) & (n_live.min(1) > 0))
    x = h[r, -1]
    current = live[r]
    n = len(r)
    row = np.arange(n)
    with np.load(OUT / "pressgrid-local.npz") as z:
        np.testing.assert_array_equal(z["live"][r], current)
        np.testing.assert_array_equal(z["ages"], [128, 64, 0])
        carrier = z["carrier"][r]
        route = z["dist"][r, ..., 0]
        nav = z["nav"][r, :, -1]
    path = project(d.iloc[r].reset_index(drop=True), x, nav)
    scores = exposure(d, h, r, path, x)
    alive = current[:, :5]
    c = carrier[:, :5]
    dist = route[:, :, -1]
    power = np.exp(-dist / 1200) * current[:, None, :]
    t, ct = power[:, :, :5].sum(2), power[:, :, 5:].sum(2)
    main = t.argmax(1)
    clock = d.seconds.to_numpy()[r]
    urgency = np.exp(-np.maximum(115 - clock, 0) / 30)
    pressure = urgency * ((t - ct)[row, main] - (t - ct)[row, 1 - main])
    np.testing.assert_allclose(3 * pressure, features["contrast"][r, 0], atol=1.0e-5)
    choice = np.where(c.any(1), (power[:, :, :5] * c[:, None, :]).sum(2).argmax(1), main)
    b = alive.sum(1)
    # Carrier when known. Otherwise average living attackers. Keep a
    # carrier-absent indicator in every matched comparison.
    mass = np.where(c.any(1)[:, None], c, alive / b[:, None])
    focus = mass * alive
    progress = ((route[:, :, 0] - dist) / 450).clip(-1, 1)
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    gun = np.load(OUT / "fireclock-local.npz")["counts"][r].any(1)
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1, 0].any(1)
    speed = np.linalg.norm(x[..., :3] - h[r, -3, :, :3], axis=2).clip(max=260)

    def side(v):
        return (v * current).reshape(n, 2, 5).sum(2)

    num = n_live[r]
    hp, armor, gear = x[..., 5:8].transpose(2, 0, 1)
    force = np.c_[
        num,
        side(hp),
        side(armor),
        side(gear),
        side(gear >= 3500),
        num[:, 0] == num[:, 1],
        num[:, 0] * num[:, 1],
        clock,
        urgency,
        num * urgency[:, None],
        c.any(1),
        urgency * c.any(1),
    ]
    contrast = np.c_[force, pressure]
    time_left = np.maximum(115 - clock, 0)
    bomb_dist = (dist[:, :, :5] * focus[:, None, :]).sum(2)
    advance = (progress[:, :, :5] * focus[:, None, :]).sum(2)
    lead = bomb_dist[row, choice]
    opportunity = np.c_[
        lead,
        bomb_dist[row, 1 - choice],
        advance[row, choice],
        ct[row, choice],
        ct[row, 1 - choice],
        t[row, choice],
        np.maximum(lead / 220 + 3.2 - time_left, 0),
        lead * urgency,
    ]
    activity = np.c_[
        side(gun),
        side(steps),
        side(speed),
        side(ready),
        side(item == 4),
        (gun[:, :5] * focus).sum(1),
        (ready[:, :5] * focus).sum(1),
    ]
    gap = np.linalg.norm(x[:, 5:, None, :3] - x[:, None, :5, :3], axis=3)
    pair = current[:, 5:, None] & current[:, None, :5]
    direct = np.exp(-gap / 800) * pair

    # Threat to carrier vs any T, including straight-line proximity and
    # current CT aim whether or not the lane is presently visible.
    def summary(v):
        return np.c_[v.max((1, 2)), (v.max(1) * focus).sum(1)]

    aim = degrees(x)
    facing = np.exp(-aim[:, 5:, :5] / 16)
    returning = np.exp(-aim[:, :5, 5:].transpose(0, 2, 1) / 16)
    spot = np.c_[
        summary(direct),
        summary(facing * direct),
        summary(returning * direct),
        summary(scores["live"][:, 0]),
        summary(scores["geometry"][:, 0]),
    ]
    controls = np.c_[contrast, opportunity, activity, spot]
    forms = dict(
        state=force,
        contrast=contrast,
        access=np.c_[contrast, opportunity],
        activity=np.c_[contrast, opportunity, activity],
        control=controls,
    )

    # Static ray at cutoff already in controls. Keep only future
    # hypothetical waypoint lanes that are currently blocked.
    def planned(name):
        v = scores[name]
        ahead = v[:, 1:].reshape(n, 2, len(LIMITS), 5, 5)
        return ahead.max(2) * (scores["geometry"][:, 0, None] == 0)

    def lane(v, which):
        chosen = v[row, which]
        other = v[row, 1 - which]
        same = summary(chosen)
        alternative = summary(other)
        approach = progress[row, which, :5]
        toward = (chosen.max(1) * approach * focus).sum(1)
        return np.c_[same, same * urgency[:, None], alternative[:, 1], toward]

    for name in ("live", "geometry", "dry", "old", "peer"):
        forms[name] = np.c_[controls, lane(planned(name), choice)]
    risk = planned("live")
    new = planned("locked")
    hard = new[row, choice]
    primary = risk[row, choice]
    forms["other"] = np.c_[controls, lane(risk, 1 - choice)]
    forms["static"] = np.c_[controls, lane(planned("geometry"), choice), lane(risk, choice)]
    forms["held"] = np.c_[controls, lane(new, choice)]
    forms["pressure_path"] = np.c_[contrast, lane(risk, choice)]
    forms["current_only"] = np.c_[contrast, spot]
    forms["present_path"] = np.c_[contrast, spot, lane(risk, choice)]
    assert all(np.isfinite(z).all() for z in forms.values())
    meta = dict(
        signals=np.stack([gun, steps, ready, speed, item == 4], axis=2),
        peer=rotate(current),
        counter=returning * direct,
        geo=planned("geometry")[row, choice],
        oldhard=planned("old_hard")[row, choice],
        althard=new[row, 1 - choice],
        pair=pair,
        direct=direct,
        face=facing * direct,
        old=planned("old")[row, choice],
        alt=risk[row, 1 - choice],
        named=hard.any((1, 2)),
        free=~scores["geometry"][:, 0].any((1, 2)),
        carrier=c.any(1),
        late=clock >= 80,
        one=num.min(1) == 1,
        focus=focus,
        primary=primary,
        hard=hard,
        nav=(nav[row, choice, :5] | ~alive).all(1),
        approaching=advance[row, choice] > 0.15,
    )
    return r, forms, meta


def labels(d, r):
    # First opposition firearm damage by three seconds, retaining short
    # rounds and counting simultaneous sides outside the CT-first class.
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, ..., 0]
    timing = np.where(gun > 0, gun, 999)
    ct = timing[:, 5:, :5].min((1, 2))
    t = timing[:, :5, 5:].min((1, 2))
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    assert (delay > 0).all()
    targets = dict(win=d.win.to_numpy(int)[r], ct_first=(ct < t) & (ct <= 192), plant20=delay <= 20)
    return targets, timing[:, 5:, :5], timing[:, :5, 5:].transpose(0, 2, 1), delay


def estimate(d, n, r, forms, targets):
    seen = np.zeros(len(r), int)
    out = {key: {name: np.full(len(r), np.nan) for name in forms} for key in targets}
    for a, b in partners(d, r, n, "both", True):
        seen[b] += 1
        assert not set(d["map"].iloc[r[a]]) & set(d["map"].iloc[r[b]])
        for name, x in forms.items():
            scale = StandardScaler().fit(x[a])
            train, test = scale.transform(x[a]), scale.transform(x[b])
            for label, y in targets.items():
                model = LogisticRegression(C=0.006, solver="newton-cholesky", tol=1.0e-6, max_iter=60)
                model.fit(train, y[a])
                assert model.n_iter_.max() < 60
                out[label][name][b] = model.predict_proba(test)[:, 1]
    assert (seen == 1).all()
    assert all(np.isfinite(p).all() for bank in out.values() for p in bank.values())
    return out


def summary(d, n, r, targets, pred, m):
    rd = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    seq = np.lexsort((d.seconds.to_numpy()[r], rd))
    first = np.zeros(len(r), bool)
    first[seq[np.unique(rd[seq], return_index=True)[1]]] = True
    refs = dict(
        state="state",
        contrast="state",
        access="contrast",
        activity="access",
        control="activity",
        static="geometry",
        pressure_path="contrast",
        current_only="contrast",
        present_path="current_only",
    )
    for scope, use in dict(
        all=r >= 0,
        first=first,
        core=r < n,
        extra=r >= n,
        blocked=m["free"],
        late=m["late"],
        carrier=m["carrier"],
        small=m["one"],
    ).items():
        diff = intervals(d.iloc[r[use]])
        for label, y in targets.items():
            loss = {key: np.square(value[use] - y[use]) for key, value in pred[label].items()}
            for key, l in loss.items():
                if scope != "all" and key not in ("contrast", "control", "live", "geometry", "old", "pressure_path"):
                    continue
                ref = refs.get(key, "control")
                paired = diff(l - loss["live"])
                yield dict(
                    task=label,
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=use.sum(),
                    rounds=len(np.unique(rd[use])),
                    rate=y[use].mean(),
                    mean=pred[label][key][use].mean(),
                    brier=l.mean(),
                    **diff(loss[ref] - l),
                    live_gain=paired["gain"],
                    live_low=paired["low"],
                    live_high=paired["high"],
                )


def describe(d, n, r, m, targets, ct, t, delay):
    rd = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for scope, use in dict(
        all=r >= 0, core=r < n, extra=r >= n, blocked=m["free"], carrier=m["carrier"], approaches=m["approaching"]
    ).items():
        for key, mask in dict(covered=m["named"], open=~m["named"]).items():
            ix = np.flatnonzero(use & mask)
            order = np.lexsort((d.seconds.to_numpy()[r[ix]], rd[ix]))
            selected = ix[order[np.unique(rd[ix][order], return_index=True)[1]]]
            for label, j in (("all", ix), ("first", selected)):
                if not len(j):
                    continue
                hit = (ct[j] <= 192) & m["hard"][j]
                ret = (t[j] <= 192) & m["hard"][j]
                won = targets["win"][j].astype(bool)
                yield dict(
                    task="audit_" + label,
                    scope=scope,
                    model=key,
                    n=len(j),
                    rounds=len(np.unique(rd[j])),
                    rate=won.mean(),
                    won=won.sum(),
                    plant20=targets["plant20"][j].sum(),
                    won_no_plant=(won & ~np.isfinite(delay[j])).sum(),
                    ct_first=targets["ct_first"][j].sum(),
                    ct_any=(ct[j] <= 192).any((1, 2)).sum(),
                    hit=hit.any((1, 2)).sum(),
                    t_hit=ret.any((1, 2)).sum(),
                    valid_nav=m["nav"][j].sum(),
                )


def benchmark(d, r, pred):
    """Apply prospectively eligible corrections on the original benchmark.

    Use half the held log-odds difference against the same pressure
    control, leaving postplant and exact endpoints invariant. The correction
    fit excludes both test teams, map and event. The saved comparator
    forecasts retain their original held-team or held-map protocols.
    """
    from gaplift16 import references
    from order16 import weights
    from scipy.special import expit, logit

    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    ix = r < n
    obs = r[ix]
    np.testing.assert_array_equal(y, d.win.to_numpy()[:n])
    groups = pd.factorize(dev.series)[0]
    count = groups.max() + 1
    draw = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=10000)
    for split in ("teams", "maps"):
        p = references(split, y, w)["candidate"]
        with np.load(OUT / f"presswin-{split}-local.npz") as z:
            change = 0.5 * (z["contrast"] - z["base"])
        prior = p.copy()
        touch = (p > 0) & (p < 1) & (change != 0)
        prior[touch] = expit(logit(p[touch]) + change[touch])
        before = (prior - y) ** 2
        eligible = (prior[obs] > 0) & (prior[obs] < 1)
        sel = obs[eligible]
        for model, ref in (
            ("contrast", "contrast"),
            ("live", "control"),
            ("control", "contrast"),
            ("geometry", "control"),
            ("current_only", "contrast"),
            ("pressure_path", "contrast"),
            ("present_path", "current_only"),
            ("other", "control"),
            ("activity", "access"),
            ("access", "contrast"),
        ):
            shift = logit(pred[model][ix].clip(1e-9, 1 - 1e-9)) - logit(pred[ref][ix].clip(1e-9, 1 - 1e-9))
            q = prior.copy()
            q[sel] = expit(logit(prior[sel]) + 0.5 * shift[eligible])
            loss = (q - y) ** 2
            by_series = np.bincount(groups, weights=w * (before - loss))
            lo, hi = np.quantile(draw @ by_series, [0.025, 0.975])
            yield dict(
                task="benchmark",
                scope=split,
                model=model,
                ref=ref,
                n=n,
                eligible=len(sel),
                rate=w @ y,
                mean=w @ q,
                brier=w @ loss,
                gain=w @ (before - loss),
                low=lo,
                high=hi,
                positive=(by_series > 0).sum(),
            )


def pair_calls(d, r, m, ct, t):
    """At the first hard opening when all rays are blocked, name one pair.

    Compare methods at the same time. A zero score falls back to proximity
    to handle missing opportunities for alternative aim/site controls.
    """
    rd = d.iloc[r].groupby(["series", "demo", "round"]).ngroup().to_numpy()
    ix = np.flatnonzero(m["free"] & m["named"])
    order = np.lexsort((d.seconds.to_numpy()[r[ix]], rd[ix]))
    j = ix[order[np.unique(rd[ix][order], return_index=True)[1]]]
    rank = m["primary"] * m["hard"]
    for scope, use in dict(blocked=r >= 0, multi=m["pair"].sum((1, 2)) > 1).items():
        rows = j[use[j]]
        diff = intervals(d.iloc[r[rows]])
        for name, val in dict(
            live=rank,
            nearest=m["direct"],
            current=m["face"],
            old=m["old"],
            alternate=m["alt"],
            old_locked=m["old"] * m["oldhard"],
            alternate_locked=m["alt"] * m["althard"],
        ).items():
            score = np.where(val.any((1, 2))[:, None, None], val, m["direct"])
            k = score[rows].reshape(len(rows), -1).argmax(1)
            a, b = np.divmod(k, 5)
            assert m["pair"][rows, a, b].all()
            lag = ct[rows, a, b]
            reverse = t[rows, a, b]
            hit = lag <= 192
            if name == "live":
                base = hit.astype(int)
                orig = k
            yield dict(
                task="pair",
                scope=scope,
                model=name,
                n=len(rows),
                hit=hit.sum(),
                rate=hit.mean(),
                t_hit=(reverse <= 192).sum(),
                ct_first=(hit & (lag < reverse)).sum(),
                different=(orig != k).sum(),
                half_lead=(hit & (lag >= 32)).sum(),
                second_lead=(hit & (lag >= 64)).sum(),
                **diff(base - hit),
            )


def pair_models(d, n, r, m, ct):
    """Held forecasts on all living pairs where CT-to-T rays are blocked.

    Feature groups for the named pair use their own recordings (steps,
    shots, motion, readiness) or cyclic same-side substitutions. Neither a
    step nor a shot implies audibility. Paired Brier gains weight each
    living pair equally, except equal_round, and cluster by event.
    """
    a, i, j = np.where(m["pair"] & m["free"][:, None, None])

    def get(key):
        return m[key][a, i, j]

    u = r[a]
    y = (ct[a, i, j] <= 192).astype(int)
    direct = get("direct")
    T, CT = m["pair"].any(1).sum(1)[a], m["pair"].any(2).sum(1)[a]
    simple = np.c_[direct, direct**2, T, CT, m["carrier"][a], d.seconds.to_numpy()[u], m["focus"][a, j]]
    now = np.c_[simple, get("face"), get("counter")]

    def cues(k, l):
        return np.c_[m["signals"][a, k], m["signals"][a, l]]

    full = np.c_[now, cues(i + 5, j)]
    signal = cues(i + 5, j)
    alter = cues(m["peer"][a, i + 5], m["peer"][a, j])
    motion = np.c_[now, signal[:, [2, 3, 4, 7, 8, 9]]]
    shot = [0, 5]
    step = [1, 6]
    forms = dict(
        near=simple,
        face=now,
        activity=full,
        motion=motion,
        steps=np.c_[motion, signal[:, step]],
        shots=np.c_[motion, signal[:, shot]],
        wrong_sound=np.c_[motion, alter[:, shot + step]],
        wrong_shots=np.c_[motion, alter[:, shot], signal[:, step]],
        wrong_steps=np.c_[motion, signal[:, shot], alter[:, step]],
        wrong=np.c_[now, cues(m["peer"][a, i + 5], m["peer"][a, j])],
        site=np.c_[full, get("primary"), get("hard")],
        old=np.c_[full, get("old"), get("oldhard")],
        projected=np.c_[full, get("geo")],
        alternative=np.c_[full, get("alt"), get("althard")],
    )
    bank = estimate(d, n, u, forms, dict(hit=y))["hit"]
    refs = dict(near="near", face="near", activity="face", wrong="face", motion="face", steps="motion", shots="motion")
    for scope, use in dict(all=a >= 0, core=u < n, extra=u >= n).items():
        diff = intervals(d.iloc[u[use]])
        losses = {name: (p[use] - y[use]) ** 2 for name, p in bank.items()}
        for name, v in losses.items():
            ref = refs.get(name, "activity")
            paired = diff(v - losses["site"])
            owned = diff(v - losses["activity"])
            yield dict(
                task="paired_hit",
                activity_gain=owned["gain"],
                activity_low=owned["low"],
                activity_high=owned["high"],
                scope=scope,
                model=name,
                ref=ref,
                n=use.sum(),
                hit=y[use].sum(),
                rate=y[use].mean(),
                mean=bank[name][use].mean(),
                brier=v.mean(),
                **diff(losses[ref] - v),
                live_gain=paired["gain"],
                live_low=paired["low"],
                live_high=paired["high"],
            )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, x, m = inputs(d, h)
    targets, ct, t, delay = labels(d, r)
    pred = estimate(d, n, r, x, targets)
    rows = [
        *summary(d, n, r, targets, pred, m),
        *describe(d, n, r, m, targets, ct, t, delay),
        *benchmark(d, r, pred["win"]),
        *pair_calls(d, r, m, ct, t),
        *pair_models(d, n, r, m, ct),
    ]
    table = pd.DataFrame(rows)
    table.round(8).to_csv(OUT / "leanexit.csv", index=False)
    print(
        table.query(
            "scope=='all' and task in ['win','ct_first','plant20'] "
            "and model in ['contrast','access','control','live','geometry','old','peer','pressure_path']"
        )[["task", "model", "ref", "brier", "gain", "low", "high", "live_gain"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
