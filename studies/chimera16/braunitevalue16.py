"""Braunite. Do overlapping lines near a contested site add to Focus?

Exploratory spectator study on all preplant Aragonite +2 s development
readings after wounds. Refit the Pyrolusite Focus reference, including
Columbite Half. Strict excludes teams, event and map. Teams excludes
teams and event. Maps excludes map. A round can contribute multiple
closely spaced readings. First keeps its first eligible reading within
each subset. Round_weight gives each round unit total weight. Paired
95% intervals resample series holding forecasts fixed. Development
residuals across many variants informed this feature and its weights.
Intervals omit this selection and refit uncertainty.

Focus values quiet players near a likely site. Quiet requires no firing
for three seconds and no incoming rival lines now or 250 ms ago. Use
the same attacker and bomb geometry to weight the two sites, with
changes shrunk by the absolute difference in those weights.

For each site, take up to 48 farthest-spaced navigable positions within
1,024 directed units of its footprint. Cast rays from each live eye to
chest height there, limited to 1,900 units, filtering flashes and the
current smoke proxy. Test facing by horizontal cosine alone. A point
is close if any live rival has a directed route under 550 units. Use
straight-line distance if the nearest node misses by 180 or no route
exists. A point is contested if close or within a rival's .64 cone
with a clear ray. These positions are spatial proxies. They cannot
identify actual perception or imply that taking an angle causes wins.

Pair gives each side credit when at least two allies cover a point.
For close points give .8 for cosine above .64 and 1.5 for above .92.
For contested points add 1 for above .92 and 1 for above .15. Average
within site, mix as in Focus and add the T minus CT change to Focus
log odds. Equal per-point shares over covering slots sum to that change.
These are accounting shares. Test quiet-only, nonquiet, mixed and
any quiet support, all-live single coverage, unique lines and shared
views from separated vs similar bearings. Controls rotate the quiet
flag or facing among live allies, reverse facing, use one-second-old
yaw, drop smoke, remove yaw, drop the rival test or swap sites. All
controls retain Focus. Carry_only applies Pair only with a current
carrier after inspecting the carrier split.

Stage reweights the held five-second loss counts by exp(change times
sign of CT losses minus T losses) and reports the associated change in
T win probability integrated through fixed Tantalite Count prices.
Apply the difference to Focus. Advantage is the summed three-class
Brier for CT ahead, tied or T ahead over the five seconds.

Both means equal numbers and no open rival line now or 250 ms ago.
Shift uses the first crossing per round and threshold. Orient by the
side gaining probability, count its wins and misses, and compare
actual with predicted five-second loss advantages at these readings.
All features stop at the pause. Outcomes only enter scoring or the
training side of the split and completed history in Half.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pyrolusitevalue16 import (
    OUT,
    SET,
    assess,
    compare,
    designs,
    development,
    expit,
    forecasts,
    gap,
    gather,
    groups,
    labels,
    perturb,
    rotate,
    sample,
    side,
    total,
    window,
)
from smithsonitevalue16 import TriangleMesh, clear, clouds, dijkstra, graph, norm, obscured, rtcore_scene, sites
from tantaliteprice16 import COUNTS, IDS
from tantaliteprice16 import FILE as PRICE
from tidetail16 import intervals

FILE = OUT / "braunitevalue.csv"


def markers(z, body):
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"] - 192, 192)
    _, _, i, _, gun, kind, _ = e.T
    fire = (i >= 0) & (kind == 2) & (gun == 1)
    fired = np.zeros_like(z["live"])
    fired[a[fire], i[fire]] = True
    quiet = z["live"] & ~(fired | z["seen"].any((1, 2)))
    now = z["dist"][:, 0]
    hold = z["kit"][:, :, 0]
    p = expit(2 * gap((np.exp(-now[:, :, :5] / 825) * (body + 2 * hold)[:, None, :5]).sum(2)))
    dist = p[:, None] * now[:, 0] + (1 - p[:, None]) * now[:, 1]
    reach = np.exp(-dist / 1400) * z["live"]
    clarity = np.abs(2 * p - 1)
    score = total(reach * quiet) * clarity
    return p, quiet, score


def locations(adj, nodes, area):
    dist = dijkstra(adj.T, indices=area, min_only=True)
    near = np.flatnonzero(dist <= 1024)
    pts = nodes[near]
    # Farthest point sampling with a spacing floor.
    sep = norm(pts - nodes[area].mean(0))
    chosen = [sep.argmin()]
    dist = norm(pts - pts[chosen[0]])
    for _ in range(47):
        i = dist.argmax()
        if dist[i] < 150:
            break
        chosen.append(i)
        dist = np.minimum(dist, norm(pts - pts[i]))
    return near[chosen]


def field(z, frame, quiet):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    smoke = clouds(frame.assign(seconds=z["sec"]))
    x = z["x"][:, 0]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    yaw = np.deg2rad(x[:, :, 3])
    gaze = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    live = z["live"]
    peer = rotate(live)
    partner = np.take_along_axis(quiet, peer, axis=1)
    prev = np.deg2rad(z["x"][:, 3, :, 3])
    old = np.stack([np.cos(prev), np.sin(prev)], axis=-1)
    colleague = gaze[np.arange(len(gaze))[:, None], peer]
    out = {}
    slots = np.zeros((len(x), 2, 10))
    for name, idx in frame.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        nodes = tree.data
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k, area in enumerate(sites(name, nodes, meta["de_" + name])):
            pick = locations(adj, nodes, area)
            paths = dijkstra(adj.T, indices=pick).T.astype("f")
            spots = nodes[pick].astype("f")
            for lo in range(0, len(idx), 1024):
                ix = idx[lo : lo + 1024]
                poses = x[ix, :, :3]
                err, ids = tree.query(poses)
                prox = paths[ids]
                diff = spots - poses[:, :, None, :]
                direct = norm(diff)
                route = np.where((err < 180)[:, :, None] & np.isfinite(prox), np.maximum(prox, direct), direct)
                r, j, u = np.where((direct < 1900) & live[ix, :, None])
                start = eye[ix[r], j]
                target = spots[u] + [0, 0, 45]
                line = np.zeros_like(direct, bool)
                ok = clear(scene, start, target)
                raw_line = line.copy()
                raw_line[r, j, u] = ok
                good = np.flatnonzero(ok)
                ok[good] &= ~obscured(smoke, ix[r[good]], start[good], target[good])
                line[r, j, u] = ok
                toward = diff[:, :, :, :2] / norm(diff[:, :, :, :2])[..., None].clip(1.0)
                bearing = (toward * gaze[ix, :, None, :]).sum(3)
                able = line & (x[ix, :, 14, None] <= 0)
                view = able & (bearing > 0.64)
                back = able & (bearing < -0.64)
                swapped = (toward * colleague[ix, :, None, :]).sum(3)
                lagged = (toward * old[ix, :, None, :]).sum(3)
                share = able & (swapped > 0.64)
                oldcone = able & (lagged > 0.64)
                full = raw_line & (bearing > 0.64) & (x[ix, :, 14, None] <= 0)
                near = (route < 550) & live[ix, :, None]
                sets = dict(
                    main=(view, bearing),
                    partner=(share, swapped),
                    earlier=(oldcone, lagged),
                    reverse=(back, -bearing),
                    no_smoke=(full, bearing),
                    line=(able, np.ones_like(bearing)),
                    direct=(view, bearing),
                    open=(view, bearing),
                )
                for t in (0, 1):
                    sl = slice(5 * t, 5 * t + 5)
                    op = slice(5 * (1 - t), 5 * (1 - t) + 5)
                    for name0, (cone, b) in sets.items():
                        rival = near[:, op].any(1)
                        if name0 == "direct":
                            rival = ((direct[:, op] < 550) & live[ix, op, None]).any(1)
                        foe = rival | cone[:, op].any(1)
                        if name0 == "open":
                            rival = np.ones_like(rival)
                            foe = rival
                        rays = cone[:, sl]
                        broad = (
                            able[:, sl] if name0 != "no_smoke" else raw_line[:, sl] & (x[ix, sl, 14, None] <= 0)
                        ) & (b[:, sl] > 0.15)
                        narrow = rays & (b[:, sl] > 0.92)

                        def double(a):
                            return a.sum(1) >= 2

                        inputs = [(rays, rival, 0.8), (narrow, rival, 1.5), (narrow, foe, 1.0), (broad, foe, 1.0)]
                        value = sum(weight * mask * double(h) for h, mask, weight in inputs)
                        if name0 == "open":
                            value *= 0.35
                        metrics = {name0: value}
                        if name0 == "main":
                            q = quiet[ix, sl, None]
                            alt = partner[ix, sl, None]
                            cross = norm((rays[..., None] * toward[:, sl]).sum(1))
                            apart = rays.sum(1) - cross >= 0.25
                            ready = (x[ix, sl, 8, None] > 0) & (x[ix, sl, 9, None] == 0)
                            close = double(rays) & rival
                            unique = (rays.sum(1) == 1) & foe
                            metrics.update(
                                one=foe * rays.any(1) * 1.4,
                                unique=unique * 1.4,
                                solo=unique * (rays & q).any(1) * 1.4,
                                far=double(rays) & ~foe,
                                plain=3.5 * close,
                                thin=5.0 * double(narrow) * rival,
                                wide=2.5 * double(broad) * foe,
                                cross=value * apart,
                                same=value * (~apart),
                                armed=sum(w * m * double(h & ready) for h, m, w in inputs),
                                quiet=sum(w * m * double(h & q) for h, m, w in inputs),
                                loud=sum(w * m * double(h & ~q) for h, m, w in inputs),
                                support=sum(w * m * double(h) * (h & q).any(1) for h, m, w in inputs),
                                mixed=sum(w * m * (h & q).any(1) * (h & ~q).any(1) for h, m, w in inputs),
                                wrong_quiet=sum(w * m * double(h) * (h & alt).any(1) for h, m, w in inputs),
                            )
                            # Per-slot shares add up exactly within a site.
                            for h, m, w in inputs:
                                n = h.sum(1)
                                credit = w * m * (n >= 2) / n.clip(min=1)
                                slots[ix, k, sl] += (h * credit[:, None]).mean(2)
                        for label, v in metrics.items():
                            if label not in out:
                                out[label] = np.zeros((len(x), 2, 2))
                            out[label][ix, k, t] = v.mean(1)
        del mesh, scene, tri
    np.testing.assert_allclose(out["main"], slots.reshape(len(x), 2, 2, 5).sum(-1), atol=1e-6)
    return out, slots


def corrections(data, p, slots):
    conf = np.abs(2 * p - 1)

    def mix(v, w=p):
        return w * v[:, 0] + (1 - w) * v[:, 1]

    result = {k: mix(v[:, :, 0] - v[:, :, 1]) * conf for k, v in data.items()}
    raw = data["main"][:, :, 0] - data["main"][:, :, 1]
    result.update(
        wrong_site=mix(raw, 1 - p) * conf,
        both_sites=raw.mean(1) * conf,
        no_conf=mix(raw),
        small=0.5 * result["main"],
        large=1.5 * result["main"],
    )
    share = mix(slots, p[:, None]) * conf[:, None]
    np.testing.assert_allclose(total(share), result["main"], atol=1.0e-6)
    result.update(no_rival=result["open"] / 0.35, line_small=0.5 * result["line"])
    return result, share


def stage(rows, z, frame, s, pred, idx, f, delta):
    law = f[:, :36]
    prices = expit(gather(PRICE, z, s)["count"])
    np.testing.assert_allclose((law * prices).sum(1), f[:, 72], atol=1e-6, rtol=0)
    advantage = np.sign(COUNTS % 6 - COUNTS // 6)
    grid = np.eye(3)[1 + advantage]
    book = {"joint": law @ grid}
    for k, tag in [
        ("main", "stage"),
        ("small", "stage_small"),
        ("partner", "stage_partner"),
        ("wrong_site", "stage_wrong"),
    ]:
        tilt = law * np.exp(delta[k][:, None] * advantage)
        tilt /= tilt.sum(1, keepdims=True)
        book[tag] = tilt @ grid
        pred[tag] = (pred["focus"] + ((tilt - law) * prices).sum(1)).clip(0, 1)
    assess(rows, z, frame, s, "advantage", grid[IDS[idx]], book, ["stage"])
    return book


def audit(rows, z, frame, s, pred, share, p, quiet, lag, book):
    q = pred["pair"]
    old = pred["focus"]
    y = z["win"]
    _, r, n = np.unique(z["r"], return_inverse=True, return_counts=True)
    w = 1 / n[r]
    names = [
        "focus",
        "half",
        "support",
        "partner",
        "earlier",
        "wrong_site",
        "line",
        "small",
        "quiet",
        "loud",
        "plain",
        "stage",
        "carry_only",
    ]
    cost = (q - y) ** 2
    delta = np.column_stack([(pred[k] - y) ** 2 - cost for k in names])
    stats = intervals(frame, w, delta)
    for j, key in enumerate(names):
        rows.append(
            dict(
                split=s,
                scope="round_weight",
                task="win",
                n=len(n),
                model="pair",
                ref=key,
                score=np.average(cost, weights=w),
                base=np.average(cost + delta[:, j], weights=w),
                gain=np.average(delta[:, j], weights=w),
                **{k: v[j] for k, v in stats.items()},
            )
        )
    even = gap(side(z["live"])) == 0
    hidden = ~z["seen"].any((1, 2, 3))
    carry = z["kit"][:, :, 0].any(1)
    for tag, mask in [("both", even & hidden), ("other", ~(even & hidden)), ("carry", carry), ("loose", ~carry)]:
        selected = {k: pred[k][mask] for k in names + ["pair"]}
        assess(rows, dict(r=z["r"][mask]), frame.iloc[np.flatnonzero(mask)], s, tag, y[mask], selected, ["pair"])
    if s != "strict":
        return
    for cut in (0.025, 0.05, 0.075):
        ids = np.flatnonzero(np.abs(q - old) >= cut)
        ix = ids[np.unique(z["r"][ids], return_index=True)[1]]
        if not len(ix):
            continue
        lead = q[ix] > old[ix]
        hit = lead == y[ix]
        prior = np.where(lead, old[ix], 1 - old[ix])
        after = np.where(lead, q[ix], 1 - q[ix])
        lost = side(lag[ix] <= 320)
        adv = gap(lost) * np.where(lead, -1, 1)
        rows.append(
            dict(
                split=s,
                scope="shift",
                model="pair",
                task="win",
                ref="focus",
                cut=cut,
                n=len(ix),
                rounds=len(n),
                forecast=after.mean(),
                prior=prior.mean(),
                observed=hit.mean(),
                predicted_ahead=book["joint"][ix, np.where(lead, 2, 0)].sum(),
                predicted_behind=book["joint"][ix, np.where(lead, 0, 2)].sum(),
                hits=hit.sum(),
                miss=(~hit).sum(),
                ahead=(adv > 0).sum(),
                behind=(adv < 0).sum(),
                even=(adv == 0).sum(),
                gain=((prior - hit) ** 2 - (after - hit) ** 2).mean(),
            )
        )
        if cut == 0.05:
            for yes in (True, False):
                for up in (True, False):
                    keep = ix[(hit == yes) & (lead == up)]
                    if not len(keep):
                        continue
                    i = keep[np.argmax(abs(q[keep] - old[keep]))]
                    a = frame.iloc[i]
                    print(
                        "case",
                        a.pair,
                        a["map"],
                        a["round"],
                        z["tick"][i],
                        "T win",
                        old[i],
                        q[i],
                        "actual",
                        y[i],
                        "p",
                        p[i],
                        "carrier",
                        np.flatnonzero(z["kit"][i, :, 0]),
                        "live",
                        np.flatnonzero(z["live"][i]),
                        "quiet",
                        np.flatnonzero(quiet[i]),
                        "shares",
                        share[i].round(3),
                        "losses",
                        lag[i],
                        "first",
                        z["src"][i],
                        z["dst"][i],
                        z["trade"][i],
                    )


def main():
    start = time.monotonic()
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    idx, lag = labels(z)
    x, count, forms, body = designs(z, d)
    p, quiet, score = markers(z, body)
    data, slots = field(z, frame, quiet)
    delta, share = corrections(data, p, slots)
    delta["carry_only"] = delta["main"] * z["kit"][:, :, 0].any(1)
    print("features", round(time.monotonic() - start, 1))
    rows = []
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(SET, z, s)["joint"]
        ref, new = forecasts(z, x, count, forms["combined"][0], idx, f, cv, {})
        pred = compare(z, frame, s, f, idx, ref, new)
        pred["focus"] = perturb(pred["half"], 0.2 * score)
        pred.update({("pair" if k == "main" else k): perturb(pred["focus"], v) for k, v in delta.items()})
        book = stage(rows, z, frame, s, pred, idx, f, delta)
        assess(rows, z, frame, s, "win", z["win"], pred, ["pair"])
        assess(
            rows, z, frame, s, "win", z["win"], {k: pred[k] for k in ["carry_only", "focus", "half"]}, ["carry_only"]
        )
        audit(rows, z, frame, s, pred, share, p, quiet, lag, book)
        print(
            s,
            round(time.monotonic() - start, 1),
            {k: round(float(((v - z["win"]) ** 2).mean()), 7) for k, v in pred.items()},
        )
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
