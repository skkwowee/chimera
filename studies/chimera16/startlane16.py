"""Candidate paths for forecasting where a slow player goes.

Use stagekit's exact player clocks, stagelaunch's unchanged probability of
surviving 300 units away at +5s, and commitgrid's cutoff site. Test the
conditional destination model with the same strict event/team/map splits.
No realized movement or survival selects a test forecast. Score direction
among movers separately from the product forecast across all eligible clocks.

Enumerate static directed nav centers potentially reachable after moving.
They are hypothetical endpoints, not observed traffic. At each snapped
starting center use a geometric analogue of commitgrid's movement rule to
measure the fraction of candidate locations that would count as an
advance. Compare headings toward the first segment and the destination,
at three ranges. Peer and old swap yaw but preserve current opportunity.
This tests destination inference, not intention, visibility or a causal
effect of looking in a direction. Intervals resample events and series
conditional on fixed held predictions. Development only.

Test the incremental contribution of current allied movement weighted
by proximity. Keep ally positions fixed for both a stale-motion and
a rotated-motion control. Rotation excludes the focal player entirely.

To separate route-label geometry from real movement, fit a second
forecast of raw XY displacement at +5s among the same movers. This
target never uses the nav progress test. Use a shared coefficient
for X and Y on each candidate direction and a separate vector baseline
with multiscale site directions, heading, recent velocity and teammates.
Endpoint losses and gains are mean horizontal errors in game units.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from commitwave16 import binary, data, player
from exactbridge16 import partners
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import OUT, development, load_forecasts
from leanexit16 import project
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from stagekit16 import kit, still

BINS = 24
BANDS = 3
ANGLES = (np.arange(BINS) + 0.5) * 2 * np.pi / BINS


def atlas(tree, adj, origins, dist, *, vectors=False):
    """Candidate masses [start, range, first/end, heading, all/site0/site1]."""
    chart = np.zeros((len(origins), BANDS, 2, BINS, 3), dtype=np.float32)
    if vectors:
        sums = np.zeros(chart.shape[:-1] + (2,), dtype=np.float32)
    for lo in range(0, len(origins), 96):
        start = origins[lo : lo + 96]
        path, pred = dijkstra(adj, indices=start, limit=1650, return_predecessors=True)
        src, dest = np.where((path >= 300) & np.isfinite(path))
        disp = tree.data[dest] - tree.data[start[src]]
        straight = np.linalg.norm(disp, axis=1)
        use = (straight >= 300) & (straight <= 1250)
        src, dest, disp, straight = src[use], dest[use], disp[use], straight[use]
        band = np.digitize(straight, [600, 900])
        gain = dist[start[src]] - dist[dest]
        ok = (np.abs(gain) <= np.minimum(1600, 2 * straight + 100)[:, None]).all(1)
        advance = (gain >= 300) & (gain - gain[:, ::-1] >= 350) & ok[:, None]
        assert (advance.sum(1) <= 1).all()
        # First graph center at or beyond 300 path units. Use predecessors
        # from the same origin as the endpoint, not one designated route.
        near = dest.copy()
        still_moving = np.arange(len(src))
        while len(still_moving):
            prev = pred[src[still_moving], near[still_moving]]
            assert (prev >= 0).all()
            take = path[src[still_moving], prev] >= 300
            still_moving = still_moving[take]
            near[still_moving] = prev[take]
        for k, v in enumerate([tree.data[near] - tree.data[start[src]], disp]):
            theta = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi)
            angle = np.minimum(BINS - 1, (theta * BINS / (2 * np.pi)).astype(int))
            loc = (src * BANDS + band) * BINS + angle
            shape = (len(start), BANDS, BINS)
            for side, sel in enumerate([np.ones(len(src), bool), advance[:, 0], advance[:, 1]]):
                chart[lo : lo + len(start), :, k, :, side] = np.bincount(loc[sel], minlength=np.prod(shape)).reshape(
                    shape
                )
            if vectors:
                # Mean direction at the endpoint, indexed by departure
                # heading or by endpoint heading. No site labels here.
                for axis in range(2):
                    sums[lo : lo + len(start), :, k, :, axis] = np.bincount(
                        loc, disp[:, axis] / straight, minlength=np.prod(shape)
                    ).reshape(shape)
    np.testing.assert_array_equal(chart.sum(3)[:, :, 0], chart.sum(3)[:, :, 1])
    return (chart, sums) if vectors else chart


def support(h, r, j, live):
    """Pool one-second teammate velocities over candidate headings."""
    slots = j[:, None] // 5 * 5 + np.arange(5)
    row = np.arange(len(j))[:, None]
    other = live[row, slots] & (slots != j[:, None])
    distance = np.linalg.norm(h[r[:, None], -1, slots, :3] - h[r, -1, j, None, :3], axis=2)
    proximity = np.exp(-distance / 550) * other
    order = np.broadcast_to(np.arange(5), slots.shape).copy()
    for step in range(4, 0, -1):
        source = (np.arange(5) + step) % 5
        order = np.where(other & other[:, source], source, order)
    np.testing.assert_array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(5), slots.shape))

    def offsets(k):
        return h[r[:, None], k, slots, :2] - h[r[:, None], k - 2, slots, :2]

    def score(v):
        speed = np.minimum(1, np.linalg.norm(v, axis=2) / 150)
        direction = np.arctan2(v[..., 1], v[..., 0])
        field = ((1 + np.cos(direction[..., None] - ANGLES)) * 0.5) ** 5
        return 0.12 + ((speed * proximity)[..., None] * field).sum(1)

    now = offsets(-1)
    return np.stack([score(now), score(offsets(-3)), score(now[row, order])], axis=1).astype(np.float32)


def geometry(d, h, g, t, i, j, *, vectors=False):
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    r = t["r"][i]
    loc = h[r, -1, j, :3]
    peer = g["peer"][i, j]
    face = h[r, -1, j, 3]
    heading = np.stack([face, h[r, -3, j, 3], h[r, -1, peer, 3]], 1)
    ang = np.deg2rad(heading)
    # Keep low nonzero mass behind the player. CS players can backpedal.
    align = 0.03 + ((1 + np.cos(ang[:, :, None] - ANGLES)) * 0.5) ** 5
    v = loc[:, :2] - h[r, -2, j, :2]
    scale = np.minimum(1.0, np.linalg.norm(v, axis=1) / 30)
    theta = np.arctan2(v[:, 1], v[:, 0])
    motion = 0.03 + ((1 + np.cos(theta[:, None] - ANGLES)) * 0.5) ** 5
    weight = np.concatenate([align, motion[:, None]], axis=1).astype(np.float32)
    stats = np.zeros((len(i), 4, BANDS, 2, 2), dtype=np.float32)
    available = np.zeros((len(i), BANDS, 3), dtype=np.float32)
    anchored = np.zeros(len(i), bool)
    if vectors:
        mean = np.zeros((len(i), BANDS, 2), np.float32)
        tilt = np.zeros_like(stats)
        links = support(h, r, j, g["live"][i])
        allied = np.zeros((len(i), 3, BANDS, 2, 2), np.float32)
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        roots = sites(m, tree.data, info["de_" + m])
        dist = np.column_stack([routes(tree, adj, site, tree.data)[0][:, 0] for site in roots])
        error, node = tree.query(loc[ix])
        ok = error < 180
        anchored[ix] = ok
        origin, back = np.unique(node[ok], return_inverse=True)
        cache = atlas(tree, adj, origin, dist, vectors=vectors)
        if vectors:
            cache, sums = cache
        rows = ix[ok]
        for lo in range(0, len(rows), 1500):
            q = rows[lo : lo + 1500]
            counts = cache[back[lo : lo + len(q)]]
            if not len(q):
                continue
            flip = t["site"][i[q]] == 1
            counts[flip] = counts[flip][..., [0, 2, 1]]
            raw = counts[:, :, 0].sum(2)
            uniform = raw[..., 1:] / raw[..., :1].clip(min=1)
            available[q, :, :2] = uniform
            available[q, :, 2] = raw[..., 0] > 0
            weighted = np.einsum("nhb,nrlbc->nhrlc", weight[q], counts)
            p = weighted[..., 1:] / weighted[..., :1].clip(min=0.001)
            stats[q] = p - uniform[:, None, :, None, :]
            if vectors:
                mass = sums[back[lo : lo + len(q)]]
                mean[q] = mass[:, :, 0].sum(2) / raw[..., :1].clip(min=1)
                bearing = np.einsum("nhb,nrlbc->nhrlc", weight[q], mass)
                tilt[q] = bearing / weighted[..., :1].clip(min=0.001) - mean[q, None, :, None, :]
                weights = np.einsum("nhb,nrlbc->nhrlc", links[q], counts)
                allied[q] = weights[..., 1:] / weights[..., :1].clip(min=0.001) - uniform[:, None, :, None, :]
        print(m, len(rows), len(origin), flush=True)
    assert np.isfinite(stats).all() and (np.abs(stats) <= 1.001).all()
    stats[:, 3] *= scale[:, None, None, None]
    area = available.reshape(len(i), -1)
    ret = dict(area=area, now=stats[:, 0], lag=stats[:, 1], peer=stats[:, 2], motion=stats[:, 3], anchored=anchored)
    if vectors:
        tilt[:, 3] *= scale[:, None, None, None]
        ret.update(mean=mean, tilt=tilt, allied=allied)
    return ret


def examples(h, g, t, side):
    with np.load(OUT / f"stagekit-{side}-local.npz") as f:
        i, j, y, direct = f["i"], f["j"], f["y"], f["own"]
    with np.load(OUT / f"stagelaunch-{side}-local.npz") as f:
        np.testing.assert_array_equal(i, f["i"])
        np.testing.assert_array_equal(j, f["j"])
        run, aim, moved = f["run"], f["aim"], f["moved"]
    u, v, room, forms = player(g, side)
    eligible = room & still(g)[u, v]
    np.testing.assert_array_equal(u[eligible] * 10 + v[eligible], i * 10 + j)
    np.testing.assert_array_equal(y, t["aim"][i, j])
    after = t["after"][i]
    r = t["r"][i]
    disp = np.linalg.norm(h[after.clip(min=0), -1, j, :3] - h[r, -1, j, :3], axis=1)
    np.testing.assert_array_equal(moved, t["survives"][i, j] & (disp >= 300))
    assert not (y.astype(bool) & ~moved).any()
    base = forms["full"][eligible].astype(float)
    gear, _ = kit(g)
    own = gear[i, j]
    total = gear.reshape(len(g["r"]), 2, 5, -1).sum(2)[i, side]
    return dict(i=i, j=j, base=np.c_[base, total, own], y=y, run=run, aim=aim, moved=moved, direct=direct)


def designs(x, z):
    shape = np.c_[x["base"], z["area"]]
    now = z["now"]
    n = len(now)
    combined = np.c_[shape, now.reshape(n, -1), z["motion"].reshape(n, -1)]
    extra = {}
    if "allied" in z:
        extra = {
            name: np.c_[combined, z["allied"][:, k].reshape(n, -1)]
            for k, name in enumerate(["allies", "stale_team", "rotated_team"])
        }
    return dict(
        stage=x["base"],
        geometry=shape,
        near=np.c_[shape, now[:, :, 0].reshape(n, -1)],
        far=np.c_[shape, now[:, :, 1].reshape(n, -1)],
        own=np.c_[shape, now.reshape(n, -1)],
        old=np.c_[shape, z["lag"].reshape(n, -1)],
        peer=np.c_[shape, z["peer"].reshape(n, -1)],
        motion=np.c_[shape, z["motion"].reshape(n, -1)],
        combined=combined,
        **extra,
    )


def fit(d, n, r, x, z):
    i = x["i"]
    models = designs(x, z)
    pred = {k: np.full(len(i), np.nan) for k in models}
    for k, (a, b) in enumerate(partners(d, r, n, "both", True)):
        select = b[i]
        if not select.any():
            continue
        tr = a[i] & x["moved"]
        assert not (tr & select).any() and np.isnan(pred["stage"][select]).all()
        for name, v in models.items():
            pred[name][select] = binary(v[tr], x["y"][tr], v[select])
        if k % 30 == 0:
            print(k, flush=True)
    np.testing.assert_allclose(pred["stage"], x["aim"], atol=1e-10, rtol=0)
    assert all(np.isfinite(p).all() for p in pred.values())
    return pred


@lru_cache(maxsize=24)
def draws(n):
    return np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)


def uncertainty(v, frame):
    out = {}
    for name in ["series", "event", "map"]:
        group = pd.factorize(frame[name])[0]
        mass = np.bincount(group)
        effect = np.bincount(group, v)
        n = len(mass)
        out[name + "_n"] = n
        out[name + "_up"] = (effect > 0).sum()
        if n > 1:
            out[name + "_omit_min"] = ((effect.sum() - effect) / (mass.sum() - mass)).min()
            counts = draws(n)
            out[name + "_low"], out[name + "_high"] = np.quantile((counts @ effect) / (counts @ mass), [0.025, 0.975])
    return out


def evaluate(d, n, g, t, side, x, z, pred):
    i, j = x["i"], x["j"]
    rows = t["r"][i]
    y = x["y"]
    own = z["area"].reshape(len(i), BANDS, 3)[:, :, 0]
    masks = dict(
        all=rows >= 0,
        core=rows < n,
        extra=rows >= n,
        other=g["peer"][i, j] != j,
        nuke=d["map"].to_numpy()[rows] == "nuke",
        zero=(own.max(1) == 0) & z["anchored"],
        open=(own.max(1) > 0.05) & (own.min(1) < 0.95) & z["anchored"],
    )
    pairs = (
        [(k, "stage") for k in ("geometry", "own", "combined")]
        + [(k, "geometry") for k in ("own", "near", "far", "motion")]
        + [("own", k) for k in ("old", "peer", "motion")]
        + [("combined", "own"), ("near", "far")]
        + [("allies", key) for key in ("combined", "stale_team", "rotated_team")]
    )
    out = []
    for name, subset in masks.items():
        for task in ["given_run", "integrated"]:
            use = subset & x["moved"] if task == "given_run" else subset
            choices = (
                pred if task == "given_run" else {k: x["run"] * q for k, q in pred.items()} | {"direct": x["direct"]}
            )
            controls = pairs + ([("combined", "direct")] if task == "integrated" else [])
            frame = d.iloc[rows[use]]
            loss = {k: (q[use] - y[use]) ** 2 for k, q in choices.items()}
            for key, ref in controls:
                if name != "all" and (key, ref) not in [
                    ("geometry", "stage"),
                    ("combined", "stage"),
                    ("own", "geometry"),
                    ("own", "old"),
                    ("own", "peer"),
                    ("allies", "combined"),
                ]:
                    continue
                out.append(
                    dict(
                        side=["T", "CT"][side],
                        task=task,
                        scope=name,
                        model=key,
                        ref=ref,
                        n=use.sum(),
                        hits=y[use].sum(),
                        rate=y[use].mean(),
                        forecast=choices[key][use].mean(),
                        base=loss[ref].mean(),
                        brier=loss[key].mean(),
                        gain=(loss[ref] - loss[key]).mean(),
                        **uncertainty(loss[ref] - loss[key], frame),
                    )
                )
    return out


def endpoints(d, h, g, t, n, side, x, z):
    """Predict the actual XY endpoint. No target-site progress enters the loss."""
    i, j = x["i"], x["j"]
    rows = t["r"][i]
    unique, inverse = np.unique(i, return_inverse=True)
    anchor = t["r"][unique]
    slots = (np.arange(10) + side * 5) % 10
    with np.load(OUT / "pressgrid-local.npz") as bank:
        nav = bank["nav"][anchor, :, -1][:, :, slots]
    current = h[anchor, -1, :, :6][:, slots]
    projected = project(d.iloc[anchor].reset_index(drop=True), current, nav)
    here = h[rows, -1, j, :2]
    waypoint = projected[inverse, :, :, j % 5, :2] - here[:, None, None]
    swap = t["site"][i] == 1
    waypoint[swap] = waypoint[swap, ::-1]

    def unit(v, minimum=1):
        return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=minimum)

    def yaw(angle):
        r = np.deg2rad(angle)
        return np.stack([np.cos(r), np.sin(r)], -1)

    # Strong baseline includes the actual pose, multi-scale objective
    # headings and allies' positions and motion, but no candidate paths.
    allies = g["live"][i] & (np.arange(10) // 5 == side) & (np.arange(10) != j[:, None])
    offset = h[rows, -1, :, :2] - here[:, None]
    near = allies * np.exp(-np.linalg.norm(offset, axis=2) / 650)
    vel = unit(h[rows, -1, :, :2] - h[rows, -3, :, :2], 125)
    face = yaw(h[rows, -1, j, 3])
    knife = x["base"][:, -11, None]
    assert np.isin(knife, [0, 1]).all()
    extra = np.stack(
        [
            face,
            face * knife,
            yaw(h[rows, -2, j, 3]),
            yaw(h[rows, -3, j, 3]),
            unit(here - h[rows, -2, j, :2], 30),
            unit(here - h[rows, -3, j, :2], 40),
            unit(here - h[rows, -5, j, :2], 120),
            (unit(offset) * near[..., None]).sum(1),
            (vel * near[..., None]).sum(1),
            (yaw(h[rows, -1, :, 3]) * near[..., None]).sum(1),
        ],
        axis=1,
    )
    baseline = np.concatenate([unit(waypoint.reshape(len(i), -1, 2)), extra], axis=1)
    field = np.concatenate([baseline, z["mean"]], axis=1)

    def augmented(*channels):
        return np.concatenate([field, *[z["tilt"][:, k].reshape(len(i), -1, 2) for k in channels]], axis=1)

    model = dict(
        vector=baseline,
        geometry=field,
        own=augmented(0),
        old=augmented(1),
        peer=augmented(2),
        motion=augmented(3),
        combined=augmented(0, 3),
    )
    pred = {name: np.full_like(here, np.nan, dtype=float) for name in model}
    observed = t["after"][i]
    # Use the actual endpoint only for mover training labels and evaluation.
    moved = x["moved"]
    assert (observed[moved] >= 0).all()
    truth = np.full_like(here, np.nan, dtype=float)
    truth[moved] = h[observed[moved], -1, j[moved], :2] - here[moved]
    for a, b in partners(d, t["r"], n, "both", True):
        tr = a[i] & moved
        te = b[i]
        if not te.any():
            continue
        y = truth[tr].ravel()
        for name, v in model.items():
            zfit = v[tr].transpose(0, 2, 1).reshape(-1, v.shape[1]).astype(float)
            w = np.linalg.solve(zfit.T @ zfit + 30 * np.eye(v.shape[1]), zfit.T @ y)
            pred[name][te] = np.einsum("nca,c->na", v[te], w)
    assert all(np.isfinite(p).all() for p in pred.values())
    out = []
    loss = {k: np.linalg.norm(v - truth, axis=1) for k, v in pred.items()}
    within = {k: (unit(v) * unit(truth)).sum(1) >= np.cos(np.pi / 4) for k, v in pred.items()}
    for scope, m in dict(
        all=moved, core=moved & (rows < n), extra=moved & (rows >= n), other=moved & (g["peer"][i, j] != j)
    ).items():
        frame = d.iloc[rows[m]]
        for key, ref in [
            ("combined", "vector"),
            ("geometry", "vector"),
            ("own", "geometry"),
            ("own", "old"),
            ("own", "peer"),
            ("combined", "own"),
            ("combined", "motion"),
        ]:
            if scope != "all" and key != "combined" and ref not in ("old", "peer"):
                continue
            diff = loss[ref][m] - loss[key][m]
            out.append(
                dict(
                    side=["T", "CT"][side],
                    task="endpoint",
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=m.sum(),
                    base=loss[ref][m].mean(),
                    mean_error=loss[key][m].mean(),
                    gain=diff.mean(),
                    base_45=within[ref][m].mean(),
                    within_45=within[key][m].mean(),
                    **uncertainty(diff, frame),
                )
            )
    return out, pred["combined"]


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    examples_by_side = [examples(h, g, t, side) for side in [0, 1]]
    i, j = [np.concatenate([x[k] for x in examples_by_side]) for k in ("i", "j")]
    z = geometry(d, h, g, t, i, j, vectors=True)
    rows = []
    saved = {}
    lo = 0
    for side, x in enumerate(examples_by_side):
        hi = lo + len(x["i"])
        focus = {key: val[lo:hi] for key, val in z.items()}
        pred = fit(d, n, t["r"], x, focus)
        rows.extend(evaluate(d, n, g, t, side, x, focus, pred))
        result, vector = endpoints(d, h, g, t, n, side, x, focus)
        saved[f"endpoint_{side}"] = vector
        rows.extend(result)
        saved.update({f"{k}_{side}": a for k, a in (pred | dict(i=x["i"], j=x["j"], run=x["run"])).items()})
        print("verified stagelaunch", side, flush=True)
        lo = hi
    out = pd.DataFrame(rows)
    assert not out.duplicated(["side", "scope", "task", "model", "ref"]).any()
    out.round(10).to_csv(OUT / "startlane.csv", index=False)
    np.savez_compressed(OUT / "startlane-local.npz", **saved)
    print(out.query("scope=='all' and task=='given_run'").iloc[:, :16].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
