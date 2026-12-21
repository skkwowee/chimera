"""Observed traversals as one-way map links, development spectator study.

At every cutoff compare the static site graph with links seen strictly in
earlier rounds of the same demo. Each link needs three consecutive live
samples spaced 0.5s apart, supported start and finish nodes, and plausible
horizontal travel. Each costs at least 250 units. The reverse control
flips only added links. Prior trajectories are neither guaranteed
walkability nor estimates of what a player knows.

Forecast a first entry into a 180-unit site neighborhood over five
seconds. Include every living player outside both at cutoff; death and
missing follow-up with no observed entry are misses. Aggregate scoring
uses player-clocks. Within successes test excess distance to the site
actually reached, allowing 250 units per second plus 180. Also check
stable C4 inventory and a replay zone flag independent of the site boxes.

Recompute leanforce choice and half-logit forecasts on the same clocks
and partitions. Keep unresolved C4 routes and recovery race fixed.
Directional site scoring conditional on a plant is a separate diagnostic.
Intervals resample events and series with fixed predictions. The site
score is a transformed preference, not a fitted plant probability.
Only success diagnostics use the realized entrance, not the forecasts.
Any rule that shortens paths mechanically reduces excess distance, so
the entry forecast and its reversed direction control are essential.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from commitclock16 import arrivals
from exactbridge16 import partners
from gapradar16 import sites
from history16 import DEST, OUT, development, folds, load_forecasts
from leanclock16 import fit
from leanforce16 import models
from order16 import weights
from pairpaths16 import graph
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import expit, logit

ROOT = Path.home() / ".awpy"
RADIUS = 180.0


def observations(h, tree):
    """Extract transition candidates. The graph builder enforces time order."""
    pos = h[..., :3]
    live = h[..., 5] > 0
    near, nodes = tree.query(pos)
    dx = np.linalg.norm(np.diff(pos[..., :2], axis=1), axis=-1)
    good = (
        live[:, 2:]
        & live[:, 1:-1]
        & live[:, :-2]
        & (near[:, 2:] < 90)
        & (near[:, :-2] < 90)
        & (nodes[:, 2:] != nodes[:, :-2])
        & (dx[:, 1:] <= 165)
        & (dx[:, :-1] <= 165)
        & (dx[:, 1:] + dx[:, :-1] <= 300)
    )
    r, t, i = np.where(good)
    a, b = nodes[r, t, i], nodes[r, t + 2, i]
    movement = pos[r, t, i] - pos[r, t + 2, i]
    delta = tree.data[a] - tree.data[b]
    cost = np.maximum(np.linalg.norm(delta, axis=1), 250.0)
    drop = (movement[:, 2] >= 140) & (delta[:, 2] > 120)
    # A nearly stationary player swapping nearest cells is poor support.
    ok = np.linalg.norm(movement, axis=1) >= 64
    return r[ok], a[ok], b[ok], cost[ok], drop[ok], nodes[:, -1]


def bank(adj, roots, a, b, cost):
    n = adj.shape[0]
    patch = csr_matrix((cost, (a, b)), shape=(n, n))
    # Do not lengthen any existing connection.
    mod = adj + patch - adj.sign().multiply(patch)
    return np.stack([dijkstra(mod.T, indices=dest, min_only=True) for dest in roots])


def extend(d, h, static, line, nav):
    """Update only at the start of each round, independently for each demo."""
    info = json.loads((ROOT / "maps/map-data.json").read_text())
    runs = ["drop", "up", "tracks", "reverse"]
    result = {key: static.copy() for key in runs}
    result["static"] = static
    centers = {}
    rd = d["round"].to_numpy()
    for name, ii in d.groupby("map").indices.items():
        tree, adj = graph(ROOT / "navs" / f"de_{name}.json")
        roots = list(sites(name, tree.data, info["de_" + name]))
        centers[name] = [cKDTree(tree.data[u]) for u in roots]
        r, a, b, cost, drop, node = observations(h[ii], tree)
        groups = pd.factorize(pd.MultiIndex.from_frame(d.iloc[ii][["series", "demo"]]))[0]
        for demo in np.unique(groups):
            rows = np.flatnonzero(groups == demo)
            order = rd[ii[rows]]
            for subset, keys in ((drop, runs[:2]), (np.ones(len(r), bool), runs[2:])):
                # Earliest observation of each edge. Costs depend only on
                # coordinates, so later observations cannot affect a link.
                q = np.flatnonzero((groups[r] == demo) & subset)
                q = q[np.argsort(rd[ii[r[q]]], kind="stable")]
                _, index = np.unique(a[q] * adj.shape[0] + b[q], return_index=True)
                q = q[np.sort(index)]
                when = rd[ii[r[q]]]
                previous = 0
                for turn in np.unique(order):
                    n = np.searchsorted(when, turn)
                    if n == 0:
                        continue
                    if n != previous:
                        sub = q[:n]
                        assert (rd[ii[r[sub]]] < turn).all() and (groups[r[sub]] == demo).all()
                        paths = [bank(adj, roots, t[sub], u[sub], cost[sub]) for t, u in [(a, b), (b, a)]]
                        previous = n
                    part = rows[order == turn]
                    use = ii[part]
                    for key, path in zip(keys, paths, strict=True):
                        estimate = path[:, node[part]].transpose(1, 0, 2)
                        fresh = np.minimum(static[use], np.maximum(line[use], estimate))
                        result[key][use] = np.where(nav[use], fresh, static[use])
        print("prefixes", name, len(ii), flush=True)
    for key in runs:
        # Ignore floating differences in recomputing a float32 cache.
        changed = result[key] < static - 0.001
        result[key][~changed] = static[~changed]
        assert not changed[rd == 1].any() and not changed[~nav].any()
        assert (result[key] >= line).all() and (result[key] <= static).all()
    return result, centers


def future(d, h, centers, pre, carrier):
    """No future sample or plant coordinate is passed to extend()."""
    with np.load(OUT / "commitgrid-local.npz") as f:
        r = f["r"]
        np.testing.assert_array_equal(r, np.flatnonzero(pre))
        nextrow = f["after"]
    present = nextrow >= 0
    np.testing.assert_array_equal(h[nextrow[present], -11], h[r[present], -1])
    come = np.full((len(d), 10), np.inf)
    which = np.zeros((len(d), 10), int)
    target = np.zeros(len(d), int)
    delay = np.load(OUT / "plantregion-local.npz")["delay"]
    event = np.full((len(d), 3), np.nan)
    for (s, m), ix in d.groupby(["series", "demo"]).indices.items():
        rows = np.load(DEST / "clock_local" / f"{s}_{m}.npy")[d["round"].to_numpy()[ix] - 1]
        event[ix] = rows[:, 1:4]
        diff = rows[:, 0] / 64 - d.seconds.to_numpy()[ix]
        np.testing.assert_array_equal(np.where(diff > 0, diff, np.inf), delay[ix])
    for m, j in d.iloc[r].groupby("map").indices.items():
        ix = r[j]
        dst = ix[np.isfinite(delay[ix])]
        target[dst] = np.stack([tree.query(event[dst])[0] for tree in centers[m]]).argmin(0)
        valid = j[present[j]]
        p = h[nextrow[valid], -10:]
        at = np.stack([tree.query(p[..., :3])[0] for tree in centers[m]])
        entered = (at.min(0) <= RADIUS) & (p[:, :, :, 5] > 0)
        steps = np.where(entered, np.arange(1, 11)[None, :, None] / 2, np.inf)
        come[r[valid]] = steps.min(1)
        which[r[valid]] = np.take_along_axis(at.argmin(0), steps.argmin(1)[:, None], axis=1)[:, 0]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    _, stable = arrivals(carrier, group, d.seconds.to_numpy())
    zone = (np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -1].astype(bool) & carrier).any(1)
    return come, which, delay, target, stable, zone


@lru_cache(maxsize=32)
def draws(n):
    return np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)


def compare(d, ix, before, after, w=None):
    """Paired improvements. Replicates resample whole event or series."""
    if w is None:
        w = np.ones(len(ix))
    w = w / w.sum()
    delta = before - after
    stats = dict(n=len(ix), base=w @ before, loss=w @ after, gain=w @ delta)
    for key in ("series", "event"):
        grp = pd.factorize(d[key].to_numpy()[ix])[0]
        num = np.bincount(grp, w * delta)
        mass = np.bincount(grp, w)
        n = len(num)
        stats[key] = n
        stats[key + "_up"] = (num > 1e-12).sum()
        if n >= 2:
            counts = draws(n)
            vals = (counts @ num) / (counts @ mass)
            stats[key + "_low"], stats[key + "_high"] = np.quantile(vals, [0.025, 0.975])
            stats[key + "_omit_min"] = ((num.sum() - num) / (1 - mass)).min()
    return stats


def split_masks(d, rows, n):
    area = d["map"].to_numpy()[rows]
    return dict(all=rows >= 0, core=rows < n, extra=rows >= n, nuke=area == "nuke", other=area != "nuke")


def timing(d, n, routes, come, which, stable, zone, pre, line, live, carrier):
    out = []
    outside = pre[:, None] & live & (line.min(1) > RADIUS)
    rr, jj = np.where(outside)
    successes = np.isfinite(come[rr, jj])
    print("arrivals", len(rr), successes.sum(), flush=True)
    masks = split_masks(d, rr, n)
    masks.update(t=jj < 5, ct=jj >= 5, carrier=carrier[rr, jj])
    for m in d["map"].unique():
        if m != "nuke":
            masks[m] = d["map"].to_numpy()[rr] == m
    nearest = {key: path[rr, :, jj].min(1) for key, path in routes.items()}
    for key, ref in [(key, "static") for key in routes] + [("tracks", "reverse"), ("drop", "up")]:
        path, static = routes[key], routes[ref]
        newly = (nearest[ref] > 5 * 250 + RADIUS) & (nearest[key] <= 5 * 250 + RADIUS)
        for scope, mask in masks.items():
            hit = mask & successes
            if not hit.any():
                continue
            i, j = rr[hit], jj[hit]
            loc = which[i, j]
            original = static[i, loc, j]
            revised = path[i, loc, j]
            budget = 250 * come[i, j] + RADIUS
            a = original > budget
            b = revised > budget
            misses = mask & ~successes
            out.append(
                dict(
                    task="entry5",
                    scope=scope,
                    model=key,
                    ref=ref,
                    eligible=mask.sum(),
                    changed=(revised != original).sum(),
                    old_excess=a.sum(),
                    excess=b.sum(),
                    added_hits=newly[hit].sum(),
                    added_misses=newly[misses].sum(),
                    **compare(d, i, a * 1.0, b * 1.0),
                )
            )
        # Independently observed inventory and in-zone flag, any bombsite.
        u = np.flatnonzero(pre & carrier.any(1) & ~zone & np.isfinite(stable))
        for scope, mask in split_masks(d, u, n).items():
            i = u[mask]
            budget = 250 * stable[i] + RADIUS
            loc = carrier[i].argmax(1)
            a = static[i, :, loc].min(1) > budget
            b = path[i, :, loc].min(1) > budget
            out.append(
                dict(
                    task="zone5",
                    scope=scope,
                    model=key,
                    ref=ref,
                    old_excess=a.sum(),
                    excess=b.sum(),
                    **compare(d, i, a * 1.0, b * 1.0),
                )
            )
    return out


def entry_prediction(d, n, routes, come, pre, live, carrier, line, prior):
    """Smoothed empirical rates from disjoint events, teams and maps.

    Coarse bins use player role and current route. Fine bins also receive
    common controls for current phase and observed one-second closing.
    """
    rows, slot = np.where(pre[:, None] & live & (line.min(1) > RADIUS))
    y = np.isfinite(come[rows, slot]).astype(float)
    role = (slot >= 5).astype(int) + 2 * carrier[rows, slot]
    speed = prior[rows, :, slot].min(1) - line[rows, :, slot].min(1)
    context = (d.seconds.to_numpy()[rows] >= 75).astype(int) * 3 + np.digitize(speed, [-80, 80])
    coords = routes | dict(line=line)
    codes = {}
    for name, route in coords.items():
        bins = np.minimum(15, np.floor(route[rows, :, slot].min(1) / 125)).astype(int)
        coarse = bins + 16 * role
        codes[name] = (coarse, 6 * coarse + context)
    pred = {k: np.full(len(rows), np.nan) for k in codes}
    for a, b in partners(d, np.arange(len(d)), n, "both", True):
        tr = a[rows]
        te = b[rows]
        if not te.any():
            continue
        ytr = y[tr]
        for name, (coarse, fine) in codes.items():
            g = coarse[tr]
            f = fine[tr]
            rates = (np.bincount(g, ytr, minlength=48) + 1) / (np.bincount(g, minlength=48) + 20)
            smooth = (np.bincount(f, ytr, minlength=288) + 40 * np.repeat(rates, 6)) / (
                np.bincount(f, minlength=288) + 40
            )
            assert np.isnan(pred[name][te]).all()
            pred[name][te] = smooth[fine[te]]
    assert all(np.isfinite(q).all() for q in pred.values())
    loss = {key: (q - y) ** 2 for key, q in pred.items()}
    masks = split_masks(d, rows, n)
    masks.update(t=slot < 5, ct=slot >= 5, carrier=carrier[rows, slot])
    pairs = [(k, "static") for k in loss if k != "static"] + [("tracks", "reverse"), ("tracks", "line"), ("drop", "up")]
    out = []
    for scope, test in masks.items():
        for key, ref in pairs:
            out.append(
                dict(
                    task="entry_brier",
                    scope=scope,
                    model=key,
                    ref=ref,
                    successes=int(y[test].sum()),
                    actual=y[test].mean(),
                    prediction=pred[key][test].mean(),
                    **compare(d, rows[test], loss[ref][test], loss[key][test]),
                )
            )
    return out


def pressure(path, live, carrier, z):
    """Recreate all five leanforce choice features at the given distances."""
    force = np.exp(-path / 1200) * live[:, None]
    attack = force[:, :, :5].sum(2)
    ct = force[:, :, 5:].sum(2)
    spread = attack[:, 0] - attack[:, 1]
    offset = spread - (ct[:, 0] - ct[:, 1])
    late = 3 * np.exp(-z["left"].clip(0) / 30)
    travel = z["travel"].copy()
    held = z["held"]
    np.testing.assert_array_equal(held, carrier.any(1))
    travel[held] = (path[held] * carrier[held, None]).sum(2)
    known = z["known"]
    slope = 2 * spread + ((travel[:, 1] - travel[:, 0]) / 1600).clip(-2, 2) * known
    focus = attack.argmax(1)
    tilt = late * offset * np.tanh(slope)
    budget = expit((z["left"][:, None] - 3.2 - travel / 220) / 2)
    enough = budget.max(1)
    tight = 3 * (1 - enough) * known
    far = 3 * (enough - budget[np.arange(len(focus)), focus]) * known
    strength = late * (travel.min(1) / 3000).clip(0, 2) * known
    features = np.c_[tilt, tight, far, strength, late * z["race"]]
    return features, expit(2 * slope), travel


def site_metrics(d, n, pre, carrier, zone, delay, target, travel, scores):
    """Held no-plant rule, independent of ground location, and site score."""
    rows = []
    eligible = pre & carrier.any(1) & ~zone
    ix = np.flatnonzero(pre & (delay <= 20))
    y = target == 0
    err = {k: (q - y) ** 2 for k, q in scores.items()}
    for scope, m in split_masks(d, ix, n).items():
        r = ix[m]
        for k, ref in [(k, "static") for k in scores if k != "static"] + [("tracks", "reverse"), ("drop", "up")]:
            rows.append(
                dict(
                    task="site20",
                    scope=scope,
                    model=k,
                    ref=ref,
                    successes=((scores[k][r] > 0.5) == y[r]).sum(),
                    **compare(d, r, err[ref][r], err[k][r]),
                )
            )
    # Evaluate the short plant bound without forcing the eventual site.
    ix = np.flatnonzero(eligible & (delay <= 10))
    limit = (delay - 3.2) * 250
    for scope, m in split_masks(d, ix, n).items():
        r = ix[m]
        for k, ref in [(k, "static") for k in travel] + [("tracks", "reverse"), ("drop", "up")]:
            base = travel[ref].min(1) > limit
            miss = travel[k].min(1) > limit
            rows.append(
                dict(
                    task="plant10",
                    scope=scope,
                    model=k,
                    ref=ref,
                    old_excess=base[r].sum(),
                    excess=miss[r].sum(),
                    **compare(d, r, base[r] * 1.0, miss[r] * 1.0),
                )
            )
    return rows


def values(d, dev, pre, state, book, z, features):
    n = len(dev)
    np.testing.assert_allclose(book["choice"], features["static"], atol=1e-10)
    # Hold the timing and recovery block fixed, then the pressure term.
    features["pressure_only"] = np.c_[features["tracks"][:, 0], features["static"][:, 1:]]
    features["timing_only"] = np.c_[features["static"][:, 0], features["tracks"][:, 1:]]
    features["count"] = np.c_[features["static"], features["static"][:, 0] * z["small"]]
    features["tracks_count"] = np.c_[features["tracks"], features["tracks"][:, 0] * z["small"]]
    np.testing.assert_allclose(book["count"], features["count"], atol=1e-10)
    y = d.win.to_numpy()
    w = weights(dev)
    out = []
    for split in ("maps", "teams", "mixed"):
        if split == "mixed":
            r = np.flatnonzero(pre)
            parts = ((r[a], r[b]) for a, b in partners(d, r, n, "both", True))
        else:
            r = np.arange(n)
            parts = ((a[pre[a]], b[pre[b]]) for _, _, a, b in folds(d, split == "maps") if pre[b].any())
        blocks = (
            features if split != "mixed" else {k: features[k] for k in ("static", "drop", "up", "tracks", "reverse")}
        )
        raw, used = fit(state, blocks, y, parts)
        np.testing.assert_array_equal(used, pre if split == "mixed" else pre & (np.arange(len(d)) < n))
        if split == "mixed":
            pred = {k: expit(v[r]) for k, v in raw.items()}
            with np.load(OUT / "leanfield-local.npz") as f:
                np.testing.assert_array_equal(r, f["r"])
                np.testing.assert_allclose(pred["static"], f["choice"], atol=1e-9, rtol=0)
            mass = weights(d.iloc[r])
        else:
            with np.load(OUT / f"presswin-{split}-local.npz") as f:
                original = f["base"]
            with np.load(OUT / f"leanforce-{split}-local.npz") as f:
                base = f["base"]
                mask = pre[r] & (base > 0) & (base < 1)
                pred = {}
                for key, val in raw.items():
                    q = base.copy()
                    q[mask] = expit(logit(base[mask]) + 0.5 * (val[r][mask] - original[mask]))
                    pred[key] = q
                np.testing.assert_allclose(pred["static"], f["choice"], atol=1e-9, rtol=0)
                np.testing.assert_allclose(pred["count"], f["count"], atol=1e-9, rtol=0)
            mass = w
        pairs = [(k, "static") for k in ("drop", "up", "tracks", "reverse", "pressure_only", "timing_only")] + [
            ("tracks", "reverse"),
            ("tracks_count", "count"),
            ("drop", "up"),
        ]
        area = d["map"].to_numpy()[r]
        scopes = dict(all=r >= 0, nuke=area == "nuke", other=area != "nuke")
        if split == "mixed":
            scopes.update(core=r < n, extra=r >= n)
            pairs = [(a, b) for a, b in pairs if a in blocks and b in blocks]
        errors = {k: (v - y[r]) ** 2 for k, v in pred.items()}
        for scope, m in scopes.items():
            for k, ref in pairs:
                out.append(
                    dict(
                        task="win_" + split,
                        scope=scope,
                        model=k,
                        ref=ref,
                        **compare(d, r[m], errors[ref][m], errors[k][m], mass[m]),
                    )
                )
        print(split, "unchanged verified", flush=True)
    return out


def main():
    d, h, *_ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    with np.load(OUT / "pressgrid-local.npz") as z:
        live, c, dist, nav = z["live"], z["carrier"], z["dist"].astype(float), z["nav"][:, :, -1]
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    pre, state, book, z = models(d, h)
    static, line = dist[:, :, -1, :, 0], dist[:, :, -1, :, 1]
    routes, centers = extend(d, h, static, line, nav)
    features = {}
    scores = {}
    travel = {}
    for key, path in routes.items():
        features[key], scores[key], travel[key] = pressure(path, live, c, z)
    come, which, delay, target, stable, zone = future(d, h, centers, pre, c)
    rows = timing(d, n, routes, come, which, stable, zone, pre, line, live, c)
    rows.extend(entry_prediction(d, n, routes, come, pre, live, c, line, dist[:, :, -2, :, 1]))
    rows.extend(site_metrics(d, n, pre, c, zone, delay, target, travel, scores))
    rows.extend(values(d, dev, pre, state, book, z, features))
    out = pd.DataFrame(rows)
    assert not out.duplicated(["task", "scope", "model", "ref"]).any()
    np.testing.assert_allclose(out.base - out.loss, out.gain, atol=1e-10)
    out.round(10).to_csv(OUT / "stageroute.csv", index=False)
    print(out.query("scope=='all' and model=='tracks'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
