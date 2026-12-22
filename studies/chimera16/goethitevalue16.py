"""Goethite. Can two allies interact with the same rival soon?

Exploratory development study at preplant Aragonite +2 s clocks.
Take all living allied pairs within 1,100 straight-line units each of a
live rival whose nearest site is within 1,024 route units. Pair order
is immaterial. Contact means each ally gives or receives gun HP with
that specific rival over three seconds or until round end. Entry means
at least one does. Late extends Contact to five seconds. Damage requires
both to deal gun HP by three seconds. Trade means that rival gun-kills
one and the other returns the gun kill strictly later within 96 ticks,
both by three seconds. Labels need no future site occupancy and actual
encounters could happen elsewhere. All geometry belongs to spectator
review. No claim about player awareness, communication or causation.

Base uses current and earlier poses, exposure, yaw and pitch alignment,
equipment, health, site and rival distances, recent damage and gunfire,
range-limited gun and step proxies, and Smithsonite projected lines.
Sweep probes plausible rival steps at 64, 160 and 320 units in sixteen
directions. Reject blocked straight moves at chest and eye. Measure
each ally's unflashed smoke-filtered ray to the shifted head or chest,
within .64 and .92 horizontal cosine. Weight by exp(1.5 times alignment
to last quarter-second motion, discounted under 55 units). Test shared
coverage, individual coverage and angular separation at these points.
This frozen-height probe need not be a legal movement.

Separate keeps individual summaries. Shared keeps the shared-point
summaries and gap to weaker individual coverage. Geometry removes ally
facing from these probes. Still gives legal probes equal weight. Back
reverses rival travel. Geo_shift borrows a living teammate's travel.
Old uses one-second-old yaw. Swap cycles living teammate yaw. No_smoke
and geo_raw drop the current smoke mask. Site instead measures shared
access to nearby navigation positions within 550 route units of this
rival among Braunite's probes at the rival's nearest site. Far uses the
other site. Combined adds both Site and Sweep.

Fold-local logistic base fit with penalty 110. Add each standardized
probe group via one Newton update with penalty 210, adjusting the base
coefficients. Chain first forecasts Entry and then Contact given Entry,
using entry labels for training only. Multiply before scoring on every
held opportunity. Relay combines Geometry at the first stage and Shared
at the second. These secondary tests follow development inspection.
Strict excludes teams, event and map. Teams permits map. Maps excludes
the map alone. Paired 95% intervals resample series with forecasts fixed.
No correction for search or refit uncertainty.

First retains all eligible triples at the first qualifying clock of each
round. Episode keeps the first reading per round and triple. Blocked
means no current ray from either ally to this rival. Aligned means at
least one shared point in Sweep. Readings can overlap. Call takes the
first crossing per round with the highest forecast at that tick and
ties by input order. Median and complete are seconds to earlier and later
first exchanges on hits. Trade and two_hit count events on all calls.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from aragonitefeatures16 import sound
from braunitevalue16 import (
    OUT,
    TriangleMesh,
    clear,
    clouds,
    development,
    dijkstra,
    expit,
    graph,
    groups,
    intervals,
    locations,
    norm,
    obscured,
    rotate,
    rtcore_scene,
    sample,
    sites,
    window,
)
from competition16 import degrees
from rhodonitecue16 import logistic

FILE = OUT / "goethitevalue.csv"


def select(z):
    a, b = np.triu_indices(10, k=1)
    two = a // 5 == b // 5
    i = np.repeat(a[two], 5)
    j = np.repeat(b[two], 5)
    k = (1 - i // 5) * 5 + np.arange(100) % 5
    x = z["x"][:, 0, :, :3]
    dist = norm(x[:, :, None] - x[:, None])
    site = z["dist"][:, 0].min(1)
    live = z["live"]
    r, p = np.where(
        live[:, i] & live[:, j] & live[:, k] & (dist[:, i, k] <= 1100) & (dist[:, j, k] <= 1100) & (site[:, k] <= 1024)
    )
    return r, i[p], j[p], k[p]


def labels(z, h):
    r, i, j, k = h
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 320)
    _, tick, src, dst, gun, kind, hp = e.T
    lag = tick - z["tick"][a]
    assert (lag > 0).all() and (lag <= 320).all()
    duel = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)

    def earliest(test):
        done = duel & test
        t = np.full((len(z["r"]), 10, 10), 999, dtype="i2")
        np.minimum.at(t, (a[done], src[done], dst[done]), lag[done])
        return t

    hit = earliest((kind == 0) & (hp > 0))
    kill = earliest(kind == 1)
    give = np.c_[hit[r, i, k], hit[r, j, k]]
    take = np.c_[hit[r, k, i], hit[r, k, j]]
    first = np.minimum(give, take)
    death = np.c_[kill[r, k, i], kill[r, k, j]]
    reply = np.c_[kill[r, j, k], kill[r, i, k]]
    trade = ((reply > death) & (reply - death <= 96) & (reply <= 192)).any(1)
    completion = first.max(1)
    return (
        dict(contact=completion <= 192, damage=give.max(1) <= 192, late=completion <= 320, trade=trade),
        first,
        give,
        take,
    )


def unit(v):
    return v / norm(v)[..., None].clip(0.1)


def context(z, h):
    r, i, j, k = h
    a = np.c_[i, j]
    u = r[:, None]
    t = k[:, None]
    x = z["x"][:, 0]
    y = z["x"][:, 1]
    seen = z["seen"]
    now = degrees(x)
    old = degrees(y)
    shot = sound(z, z["x"])[:, :, :, :, :, 0].any((1, 2))
    d = norm(x[u, a, :3] - x[u, t, :3])
    pre = norm(y[u, a, :3] - y[u, t, :3])
    age = z["activity"]
    open_ray = seen[u, 0, a, t]
    aimed = np.exp(-now[u, a, t] / 21)
    attack = x[u, a, :3] - x[u, t, :3]
    sep = (unit(attack[:, 0]) * unit(attack[:, 1])).sum(1)
    angles = np.minimum(now[u, a, t], now[u, t, a])
    touch = np.exp(-np.minimum(z["last_hit"][u, a, t], z["last_hit"][u, t, a]) / 18)
    body = x[u, a]
    fire = (body[:, :, 8] > 0) & (body[:, :, 9] == 0) & (body[:, :, 14] <= 0)
    near = z["dist"][:, 0].min(1)
    count = z["live"].reshape(-1, 2, 5).sum(2)

    def limits(*features):
        return np.column_stack([v for q in features for v in (q.min(1), q.max(1))])

    base = np.c_[
        k < 5,
        count[r, k // 5],
        count[r, i // 5],
        near[r, k],
        115 - z["sec"][r],
        x[r, k, 5],
        x[r, k, 7],
        x[r, k, 14] > 0,
        x[r, k, 9],
        np.exp(-age[r, k, 0] / 16),
        norm(x[r, k, :3] - y[r, k, :3]),
        sep,
        norm(x[r, i, :3] - x[r, j, :3]),
        limits(
            d,
            d - pre,
            body[:, :, 5],
            body[:, :, 7],
            fire,
            np.exp(-age[u, a, 0] / 16),
            touch,
            open_ray,
            seen[u, 1, a, t],
            shot[u, a, t],
            shot[u, t, a],
            aimed,
            np.exp(-now[u, t, a] / 21),
            np.exp(-angles / 10) * open_ray,
            np.exp(-old[u, a, t] / 21),
            near[u, a],
        ),
    ]
    projected = limits(*[z[key][u, a * 5 + t % 5] for key in ["short", "front", "long", "fan_a", "fan_b"]])
    return base.astype(float), projected.astype(float), ~open_ray.any(1)


def direction(x):
    yaw = np.deg2rad(x[:, :, 3])
    return np.stack([np.cos(yaw), np.sin(yaw)], 2)


def rings(z, frame, h):
    r, i, j, k = h
    x = z["x"][:, 0]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    smoke = clouds(frame.assign(seconds=z["sec"]))
    theta = np.arange(16) * np.pi / 8
    rays = np.stack([np.cos(theta), np.sin(theta), np.zeros(16)], 1)
    steps = np.concatenate([v * rays for v in (64, 160, 320)]).astype("f")
    cloud = np.zeros((len(r), len(steps)), bool)
    raw = np.zeros((len(r), 2, len(steps)), bool)
    clear_now = np.zeros_like(raw)
    sub = frame.iloc[r].reset_index(drop=True)
    for m, idx in sub.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{m}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for lo in range(0, len(idx), 1800):
            ix = idx[lo : lo + 1800]
            v = np.arange(len(ix) * len(steps))
            row = ix[v // len(steps)]
            slot = v % len(steps)
            origin = chest[r[row], k[row]]
            top = eye[r[row], k[row]]
            end = origin + steps[slot]
            head = top + steps[slot]
            valid = clear(scene, origin, end) & clear(scene, top, head)
            cloud[row, slot] = valid
            for b, ally in enumerate((i, j)):
                src = eye[r[row], ally[row]]
                see = (clear(scene, src, end) | clear(scene, src, head)) & valid
                raw[row, b, slot] = see
                good = np.flatnonzero(see)
                see[good] &= ~obscured(smoke, r[row[good]], src[good], end[good])
                clear_now[row, b, slot] = see
        del mesh, scene, tri
    u = r[:, None]
    team = np.c_[i, j]
    gaze = direction(x)
    ally = gaze[u, team]
    prev = direction(z["x"][:, 3])[u, team]
    swap = gaze[u, rotate(z["live"])[u, team]]
    dest = chest[r, k, None, :2] + steps[:, :2]
    vec = unit(dest[:, None] - eye[u, team, None, :2])
    move = x[r, k, :2] - z["x"][r, 1, k, :2]
    move = move / norm(move)[:, None].clip(55)
    advance = move @ unit(steps[:, :2]).T
    other = rotate(z["live"])[r, k]
    walked = x[r, other, :2] - z["x"][r, 1, other, :2]
    borrowed = (walked / norm(walked)[:, None].clip(55)) @ unit(steps[:, :2]).T
    visibility = clear_now & (x[u, team, 14, None] <= 0)
    prior = raw & (x[u, team, 14, None] <= 0)
    common = {}
    arc = 1 - (vec[:, 0] * vec[:, 1]).sum(2)
    for key, yaw, open_line, trend in [
        ("sweep", ally, visibility, 1),
        ("still", ally, visibility, 0),
        ("back", ally, visibility, -1),
        ("old", prev, visibility, 1),
        ("swap", swap, visibility, 1),
        ("no_smoke", ally, prior, 1),
        ("geometry", ally, visibility, 1),
        ("geo_still", ally, visibility, 0),
        ("geo_back", ally, visibility, -1),
        ("geo_shift", ally, visibility, 1),
        ("geo_raw", ally, prior, 1),
    ]:
        angle = (vec * yaw[:, :, None]).sum(3)
        width = (angle > 0.64) & open_line
        direct = (angle > 0.92) & open_line
        if key.startswith("geo"):
            width = direct = open_line
        weight = np.exp(trend * 1.5 * (borrowed if key == "geo_shift" else advance)) * cloud
        weight /= weight.sum(1, keepdims=True).clip(0.1)

        def cover(mass, w=weight):
            return (mass * w[:, None]).reshape(len(mass), mass.shape[1], 3, 16).sum(3)

        own = cover(width) + cover(direct)
        strong = own.max(1)
        weak = own.min(1)
        both = width.all(1) * 1.0 + direct.all(1)
        area = cover(both[:, None])[:, 0]
        overlap = area.sum(1)
        wide = (arc * both * weight).sum(1)
        separate = (weak - area).clip(0).sum(1)
        common[key] = np.c_[strong, weak, area, wide, overlap > 0, separate]
        if key == "geometry":
            common["geo_single"] = np.c_[strong, weak, weak.sum(1) > 0]
        if key == "sweep":
            common["separate"] = np.c_[strong, weak, weak.sum(1) > 0]
            common["shared"] = np.c_[area, wide, overlap > 0, separate]
            support = overlap
    return common, support


def site_panels(z, frame, h):
    r, i, j, k = h
    x = z["x"][:, 0]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    gaze = direction(x)
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    smoke = clouds(frame.assign(seconds=z["sec"]))
    sub = frame.iloc[r].reset_index(drop=True)
    out = np.zeros((len(r), 2, 5))
    for name, idx in sub.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        nodes = tree.data
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for b, area in enumerate(sites(name, nodes, meta["de_" + name])):
            pick = locations(adj, nodes, area)
            paths = dijkstra(adj.T, indices=pick).T.astype("f")
            spots = nodes[pick].astype("f")
            rr = r[idx]
            tar = k[idx]
            err, ids = tree.query(x[rr, tar, :3])
            prox = paths[ids]
            direct = norm(x[rr, tar, None, :3] - spots)
            route = np.where((err < 180)[:, None] & np.isfinite(prox), np.maximum(prox, direct), direct)
            near = route < 550
            a, u = np.where(near)
            clock = rr[a]
            ally = []
            for actor in (i, j):
                who = actor[idx[a]]
                start = eye[clock, who]
                goal = spots[u] + [0, 0, 45]
                ok = clear(scene, start, goal) & (x[clock, who, 14] <= 0) & (norm(goal - start) < 1900)
                good = np.flatnonzero(ok)
                ok[good] &= ~obscured(smoke, clock[good], start[good], goal[good])
                angle = (unit(goal[:, :2] - start[:, :2]) * gaze[clock, who]).sum(1)
                rays = np.zeros_like(route)
                rays[a, u] = ok * ((angle > 0.64) * 1.0 + (angle > 0.92))
                ally.append(rays)
            first, second = ally
            overlap = np.minimum(first, second)
            out[idx, b] = np.c_[
                np.maximum(first.mean(1), second.mean(1)),
                np.minimum(first.mean(1), second.mean(1)),
                overlap.mean(1),
                overlap.max(1),
                near.mean(1),
            ]
        del mesh, scene, tri
    nearest = z["dist"][r, 0, :, k].argmin(1)
    row = np.arange(len(r))
    return out[row, nearest], out[row, 1 - nearest]


def fit(base, parts, cv, r, y, eligible=None):
    lengths = np.cumsum([base.shape[1]] + [a.shape[1] for a in parts.values()])
    data = np.column_stack([base, *parts.values()])
    out = {tag: np.zeros(len(y)) for tag in ["base", *parts]}
    reg = 110.0
    for tr, te in zip(*cv, strict=True):
        train, test = tr[r], te[r]
        if eligible is not None:
            train &= eligible
        raw = data[train]
        m = raw.mean(0)
        std = raw.std(0).clip(0.03)
        x = ((raw - m) / std).clip(-4, 4)
        q = ((data[test] - m) / std).clip(-4, 4)
        a = np.c_[np.ones(len(x)), x[:, : lengths[0]]]
        b = np.c_[np.ones(len(q)), q[:, : lengths[0]]]
        beta = logistic(a, y[train], penalty=reg)
        out["base"][test] = expit(b @ beta)
        w = expit(a @ beta)
        residual = y[train] - w
        w *= 1 - w
        h = a.T @ (w[:, None] * a) + np.eye(a.shape[1]) * reg
        h[0, 0] -= reg
        m = x[:, lengths[0] :]
        adj = np.linalg.solve(h, a.T @ (w[:, None] * m))
        for tag, lo, hi in zip(parts, lengths[:-1], lengths[1:], strict=True):
            v = x[:, lo:hi]
            s = adj[:, lo - lengths[0] : hi - lengths[0]]
            small = v.T @ (w[:, None] * v) - s.T @ h @ s + np.eye(hi - lo) * 210
            update = np.linalg.solve(small, v.T @ residual)
            out[tag][test] = expit(b @ (beta - s @ update) + q[:, lo:hi] @ update)
    return out


def review(rows, z, frame, h, s, task, pred, y, exposed, hidden, main, deep=False):
    r, i, j, k = h
    rr = z["r"][r]
    ix = np.arange(len(r))
    triple = rr * 1000 + 100 * i + 10 * j + k
    earliest = np.unique(triple, return_index=True)[1]
    clocks = np.unique(rr, return_index=True)[1]
    first = ix[np.isin(r, r[clocks])]
    names = list(pred)
    loss = np.column_stack([(pred[key] - y) ** 2 for key in names])
    col = names.index(main)
    masks = {"all": ix, "first": first, "episode": earliest}
    if deep:
        masks.update(blocked=ix[hidden], aligned=ix[exposed], other=ix[~exposed])
    for tag, idx in masks.items():
        sub = loss[idx]
        means = sub.mean(0)
        delta = sub - sub[:, col : col + 1]
        stats = intervals(frame.iloc[r[idx]], np.ones(len(idx)), delta)
        for n, key in enumerate(names):
            if key == main:
                continue
            rows.append(
                dict(
                    split=s,
                    scope=tag,
                    task=task,
                    model=main,
                    ref=key,
                    n=len(idx),
                    hits=y[idx].sum(),
                    rounds=len(np.unique(rr[idx])),
                    episodes=len(np.unique(triple[idx])),
                    positive_episodes=len(np.unique(triple[idx][y[idx]])),
                    forecast=pred[main][idx].mean(),
                    observed=y[idx].mean(),
                    score=means[col],
                    base=means[n],
                    gain=means[n] - means[col],
                    **{key: value[n] for key, value in stats.items()},
                )
            )


def alerts(rows, z, frame, h, pred, actual, first, give, take, support, main):
    r, i, j, k = h
    rr = z["r"][r]
    tick = z["tick"][r]
    q = pred[main]
    y = actual["contact"]
    for cut in (0.10, 0.20, 0.30):
        order = np.lexsort((np.arange(len(q)), -q, tick, rr))
        ids = order[q[order] >= cut]
        idx = ids[np.unique(rr[ids], return_index=True)[1]]
        if not len(idx):
            continue
        good = idx[y[idx]]
        miss = idx[~y[idx]]
        lead = first[good].min(1) / 64
        end = first[good].max(1) / 64
        rows.append(
            dict(
                split="strict",
                scope="call",
                task="contact",
                model=main,
                ref="base",
                n=len(idx),
                rounds=len(np.unique(rr)),
                cut=cut,
                hits=len(good),
                miss=len(miss),
                forecast=q[idx].mean(),
                prior=pred["base"][idx].mean(),
                observed=y[idx].mean(),
                median=np.median(lead) if len(good) else None,
                complete=np.median(end) if len(good) else None,
                two_hit=actual["damage"][idx].sum(),
                trade=actual["trade"][idx].sum(),
                aligned=(support[idx] > 0).sum(),
                aligned_hits=(support[good] > 0).sum(),
            )
        )
        if cut == 0.2:
            for sub in (good, miss, good[actual["trade"][good]]):
                if len(sub) == 0:
                    continue
                u = sub[np.argmax(support[sub])]
                clock = r[u]
                row = frame.iloc[clock]
                print(
                    "case",
                    row.pair,
                    row["map"],
                    row["round"],
                    tick[u],
                    "ally",
                    i[u],
                    j[u],
                    "rival",
                    k[u],
                    "score",
                    q[u],
                    "base",
                    pred["base"][u],
                    "overlap",
                    support[u],
                    "give",
                    give[u],
                    "take",
                    take[u],
                    "trade",
                    actual["trade"][u],
                    "T win",
                    z["win"][clock],
                )


def main():
    start = time.monotonic()
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    h = select(z)
    r, i, j, k = h
    actual, first, give, take = labels(z, h)
    print("selected", len(r), len(np.unique(z["r"][r])), {q: int(v.sum()) for q, v in actual.items()})
    base, projected, hidden = context(z, h)
    print("context", round(time.monotonic() - start, 1), base.shape, projected.shape)
    parts, support = rings(z, frame, h)
    print("rings", round(time.monotonic() - start, 1), np.percentile(support, [25, 50, 75, 90, 95]))
    parts["site"], parts["far"] = site_panels(z, frame, h)
    print("sites", round(time.monotonic() - start, 1), np.percentile(parts["site"][:, 2], [25, 50, 75, 90, 95]))

    parts["combined"] = np.c_[parts["site"], parts["sweep"]]
    x = np.c_[base, projected]
    one = first.min(1) <= 192
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        direct = fit(x, parts, cv, r, actual["contact"])
        marginal = fit(x, parts, cv, r, one)
        conditional = fit(x, parts, cv, r, actual["contact"], one)
        direct.update({"chain_" + k: v * conditional[k] for k, v in marginal.items()})
        direct["relay"] = marginal["geometry"] * conditional["shared"]
        checks = [
            ("contact", direct, actual["contact"], "sweep"),
            ("entry", marginal, one, "geometry"),
            (
                "two_step",
                {
                    k: direct[k]
                    for k in ["base", "sweep", "chain_base", "chain_geometry", "chain_sweep", "chain_shared", "relay"]
                },
                actual["contact"],
                "chain_base",
            ),
        ]
        if s == "strict":
            for task in ["damage", "trade", "late"]:
                slim = {k: parts[k] for k in ["sweep", "shared", "separate", "site", "geometry", "old", "swap"]}
                checks.append((task, fit(x, slim, cv, r, actual[task]), actual[task], "sweep"))
            alerts(rows, z, frame, h, direct, actual, first, give, take, support, "chain_base")
        for task, plans, y, main_model in checks:
            review(rows, z, frame, h, s, task, plans, y, support > 0, hidden, main_model, task in ["contact", "entry"])
            print(
                s,
                task,
                round(time.monotonic() - start, 1),
                {key: round(float(((p - y) ** 2).mean()), 7) for key, p in plans.items()},
            )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
