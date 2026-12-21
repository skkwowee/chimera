"""Spatially and temporally filtered site distances in development.

The private archive follows islegrid r and pressgrid site order, with
five poses ending at the pause. Dead slots zeroed. For each site take
up to eight centers within 180 units and 80 vertical units, with an
unblocked static travel ray 40 above the surface. Use Gaussian weights
with scale 85. Adjust center distances for the player's displacement
along the direction to the third successor. Bound below by direct
distance to the footprint. Missing candidates fall back to the original
route. Open is this spatial average, with directed graph costs. Dist
combines 55% open with 45% prior estimate transported using the previous
heading and clamps jumps to displacement +20, then applies the lower
bound. Alt repeats with undirected graph costs. Speed is projected
progress per half second along the prior averaged route direction
(zero on the oldest frame). Project extrapolates dist by half a second
using 65% current axial displacement and 35% smoothed one-second trend.
All routes are proxies, not necessarily feasible. A large graph jump
can be a legitimate directed shortcut. No later poses enter filters.

Predict first recorded zone flag on the current C4 carrier outside the
zone at a preplant pause. Quay's live 8-tick samples through +320 must
precede plant and round end. A transfer, death, or end without a flag
on that named player counts as no entry. Current zone flags occurred
only on carriers. This is not a general player arrival or intention
label. Four outcomes: 8..64, 72..192, 200..320 ticks or no flag. Delay
uses the two later bins together and counts early arrivals as misses.
Calls are chronological first crossings per round and target. Joint
Brier sums four components. All figures are development-only. Strict
folds exclude series, both teams, map and event. Bootstrap resamples
series at fixed predictions. Positive gain favors second named model.

Distance variants independently select the nearer site at the pause.
Fixed removes holder progress but retains speed. Lag and wrong replace
smooth progress by earlier or cyclic teammate motion to that same site.
Project adds the half-second prediction to smooth. Dual concatenates
direct and original route blocks. Strong adds filtered static geometry
to dual. Hybrid adds smooth progress and projection to strong. Mix adds
spatial-only geometry and progress to dual. Several alternatives were
examined during development. Intervals are pointwise.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gapradar16 import sites
from history16 import OUT, development
from islegrid16 import FILE
from leanwarn16 import first
from pairpaths16 import graph
from passagegrid16 import read
from quaygrid16 import load
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from scipy.special import softmax
from shoalgap16 import estimates
from sight16 import TriangleMesh, clear, rtcore_scene
from tarnroute16 import unit

CACHE = OUT / "wakeroute-local.npz"


def smooth(pos, length, axis, base):
    displacement = np.diff(pos, axis=1)
    travel = np.linalg.norm(displacement, axis=-1)
    toward = (displacement * axis[:, :-1]).sum(2).clip(-130, 130)
    out = length.copy()
    for t in range(1, 5):
        carry = out[:, t - 1] - toward[:, t - 1]
        updated = carry + 0.55 * (length[:, t] - carry)
        limit = travel[:, t - 1] + 20
        out[:, t] = np.maximum(base[:, t], np.clip(updated, out[:, t - 1] - limit, out[:, t - 1] + limit))
    closing = (displacement[:, -1] * axis[:, -1]).sum(1)
    trend = (out[:, -3] - out[:, -1]) / 2
    projected = out[:, -1] - (0.65 * closing + 0.35 * trend).clip(-125, 125)
    return out, np.maximum(1, projected)


def world(name, pose, radar, settings):
    root = Path.home() / ".awpy"
    tree, adj = graph(root / "navs" / f"de_{name}.json")
    tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    mesh = TriangleMesh(scene, tri)
    n = len(pose)
    out = {k: np.zeros((n, 2, 5), "f") for k in ("dist", "alt", "open", "speed")}
    out["project"] = np.zeros((n, 2), "f")
    for part in range(0, n, 18000):
        sl = slice(part, part + 18000)
        xyz = pose[sl].reshape(-1, 3)
        gap, node = tree.query(xyz, k=8)
        centers = tree.data[node]
        dz = abs(centers[:, :, 2] - xyz[:, None, 2])
        ray = clear(scene, np.repeat(xyz, 8, axis=0) + [0, 0, 40], centers.reshape(-1, 3) + [0, 0, 40]).reshape(
            len(xyz), 8
        )
        weight = ((gap < 180) & (dz <= 80) & ray) * np.exp(-((gap / 85) ** 2))
        for site, roots in enumerate(sites(name, tree.data, settings)):
            direct = radar[sl, site, :, 1]
            raw = radar[sl, site, :, 0]
            for directed, key in [(True, "dist"), (False, "alt")]:
                costs, pred, _ = dijkstra(
                    adj.T, indices=roots, directed=directed, min_only=True, return_predecessors=True
                )
                dest = node
                for _ in range(3):
                    nxt = pred[dest]
                    dest = np.where(nxt >= 0, nxt, dest)
                direction = unit(tree.data[dest] - centers)
                adjust = ((centers - xyz[:, None]) * direction).sum(2)
                path = costs[node]
                allowed = np.isfinite(path)
                w = weight * allowed
                mass = w.sum(1)
                w = w / mass[:, None].clip(min=1e-9)
                values = np.maximum(direct.reshape(-1, 1), np.where(allowed, path, 0) + adjust)
                length = np.where(mass > 0, (w * values).sum(1), raw.ravel()).reshape(-1, 5)
                axis = unit((w[:, :, None] * unit(tree.data[dest] - xyz[:, None])).sum(1)).reshape(-1, 5, 3)
                d, p = smooth(pose[sl], length, axis, direct)
                out[key][sl, site] = d
                if directed:
                    out["open"][sl, site] = length
                    out["project"][sl, site] = p
                    out["speed"][sl, site, 1:] = (np.diff(pose[sl], axis=1) * axis[:, :-1]).sum(2).clip(-130, 130)
    del mesh, scene, tri
    return out


def prepare():
    d, h = development()[:2]
    with np.load(FILE) as f:
        r = f["r"]
    with np.load(OUT / "radargrid-local.npz") as f:
        grid = f["dist"][r]
        live = f["live"][r]
        lags = f["lags"]
    with np.load(OUT / "pressgrid-local.npz") as f:
        np.testing.assert_allclose(grid[:, :, ::2], f["dist"][r], atol=0.001)
    info = json.loads((Path.home() / ".awpy/maps/map-data.json").read_text())
    out = dict(r=r, live=live, lags=lags)
    for m, s in d.iloc[r].groupby("map").indices.items():
        row, j = np.where(live[s])
        ix = s[row]
        vals = world(m, h[r[ix], -5:, j, :3], grid[ix, :, :, j, :], info["de_" + m])
        for k, v in vals.items():
            if k not in out:
                out[k] = np.zeros((len(r), *v.shape[1:], 10), "f")
            out[k][ix, ..., j] = v
        print(m, len(ix), flush=True)
    for key in ("dist", "open", "alt"):
        assert (out[key] + 0.001 >= grid[..., 1]).all()
        assert np.isfinite(out[key]).all()
    assert np.array_equal((out["project"] > 0).all(1), live)
    if CACHE.exists():
        with np.load(CACHE) as f:
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(CACHE, **out)
    return d, h, grid, out


def train(x, y, test):
    mu = x.mean(0)
    sd = x.std(0).clip(0.06)
    a = np.c_[np.ones(len(x)), ((x - mu) / sd).clip(-5, 5)]
    b = np.c_[np.ones(len(test)), ((test - mu) / sd).clip(-5, 5)]
    prior = np.log((y.sum(0) + 0.5) / (len(y) + 2))
    reg = np.eye(a.shape[1]) * 80
    reg[0, 0] = 0
    pre = np.linalg.inv(np.linalg.cholesky(0.025 * (a.T @ a) + reg)).T
    z = a @ pre
    target = z.T @ y
    penalty = pre.T @ reg @ pre

    def loss(u):
        w = u.reshape(-1, 4)
        v = np.exp(z @ w + prior)
        den = v.sum(1)
        val = np.log(den).sum() - np.sum(w * target) + 0.5 * np.sum(w * (penalty @ w))
        grad = z.T @ (v / den[:, None]) - target + penalty @ w
        return val, grad.ravel()

    ans = minimize(loss, np.zeros(target.size), jac=True, method="L-BFGS-B", options={"ftol": 1e-8, "maxiter": 160})
    assert ans.success, ans.message
    return softmax((b @ pre) @ ans.x.reshape(-1, 4) + prior, axis=1)


def predict(X, y, tr, te):
    assert (te.sum(0) == 1).all()
    result = {k: np.zeros_like(y) for k in X}
    for n, (a, b) in enumerate(zip(tr, te, strict=True)):
        for name, x in X.items():
            result[name][b] = train(x[a], y[a], x[b])
        if n % 10 == 0:
            print("fit", n, flush=True)
    return result


def sample(d, h, grid, z):
    p = read()
    r = z["r"]
    np.testing.assert_array_equal(r, p["r"])
    past, future = load(dict(r=r, live=z["live"]))
    zone = past[:, -1, :, 1] > 0
    with np.load(OUT / "pressgrid-local.npz") as f:
        carry = f["carrier"][r]
    assert not (zone & ~carry).any() and not carry[:, 5:].any()
    u, j = np.where(carry & ~zone)
    assert len(u) == len(np.unique(u))
    sample = np.arange(8, 321, 8)
    right = np.minimum(p["delay"][u] * 64, p["remaining"][u])
    inzone = future[u, :40, j, 1] > 0
    current = inzone & (sample[None] < right[:, None])
    delay = np.where(current, sample, 999).min(1)
    label = np.searchsorted([64, 192, 320], delay)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], r)
        tr, te = f["strict_train"][:, u], f["strict_test"][:, u]
        state = f["base"].reshape(len(r), 10, 5, -1)[u, j]
        cue = f["cue"].reshape(len(r), 10, 5, -1)[u, j]
        tick = f["tick"][u]
    return u, j, tr, te, state, cue, tick, label, delay


def features(d, h, grid, z):
    u, j, tr, te, state, cue, tick, label, delay = sample(d, h, grid, z)
    r = z["r"]
    data = d.iloc[r[u]].reset_index(drop=True)
    pose = h[r[u], -5:, j]
    delta = np.diff(pose[:, :, :3], axis=1)
    rate = np.linalg.norm(delta, axis=-1).clip(max=145) / 125
    hp = pose[:, -1, 5] / 100
    clock = data.seconds.to_numpy() / 115
    count = z["live"][u].reshape(-1, 2, 5).sum(2)
    gun = state[:, :, 16].max(1)
    fire = cue[:, :, 0].max(1)
    close = state[:, :, 0].max(1)
    near = state[:, :, 9:11].max((1, 2))
    held = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[u], -1, j, 0] == 3
    base = np.c_[
        hp,
        clock,
        clock**3,
        count / 5,
        (count[:, 0] == 1),
        count[:, 1] == 1,
        rate[:, -1],
        rate[:, -2],
        rate.mean(1),
        gun,
        fire,
        close,
        near,
        held,
    ]
    peer = rotate(z["live"])[u, j]
    paths = dict(raw=grid[..., 0], line=grid[..., 1], opened=z["open"], smooth=z["dist"], alt=z["alt"])
    info = {}

    def block(a):
        focus = a[u, :, -1, j].argmin(1)
        other = 1 - focus
        now = a[u, focus, -1, j]
        away = a[u, other, -1, j]
        anchor = a[u, focus, -1]
        group = np.exp(-anchor / 650) * z["live"][u]
        t, ct = group.reshape(-1, 2, 5).sum(2).T
        near = np.exp(-now / 500)
        static = np.c_[near, near**2, np.exp(-away / 650), now.clip(max=2000) / 2000, t, ct, near * t, near * ct]

        def move(player, at):
            x = a[u, focus, :, player]
            slope = (x[:, at - 1] - x[:, at]).clip(-140, 140) / 125
            before = (x[:, at - 2] - x[:, at - 1]).clip(-140, 140) / 125
            steady = (x[:, at - 2] - x[:, at]).clip(-260, 260) / 250
            return np.c_[slope, before, steady, slope * near, steady * near, steady * rate[:, -1], np.minimum(slope, 0)]

        return focus, static, move(j, 4), move(j, 2), move(peer, 4)

    for name, a in paths.items():
        info[name] = block(a)
    X = {name: np.c_[base, static, move] for name, (_, static, move, _lag, _wrong) in info.items()}
    focus, static, move, lag, wrong = info["smooth"]
    now = z["dist"][u, focus, -1, j]
    forward = (now - z["project"][u, focus, j]) / 125
    projected = np.c_[forward, forward * np.exp(-now / 500), np.exp(-z["project"][u, focus, j] / 500)]
    raw = X["raw"]
    geom = np.c_[raw, info["line"][1], info["line"][2], static]
    X.update(
        project=np.c_[X["smooth"], projected],
        lag=np.c_[base, static, lag],
        wrong=np.c_[base, static, wrong],
        fixed=np.c_[base, static],
        hybrid=np.c_[geom, move, projected],
        strong=geom,
    )
    X.update(
        dual=np.c_[raw, info["line"][1], info["line"][2]],
        mix=np.c_[raw, info["line"][1], info["line"][2], info["opened"][1], info["opened"][2]],
    )
    rawdist = grid[u, info["raw"][0], :, j, 0]
    motion = np.abs(np.diff(rawdist, axis=1))
    masks = dict(
        all=np.ones(len(data), bool),
        nuke=data["map"].to_numpy() == "nuke",
        rest=data["map"].to_numpy() != "nuke",
        distant=rawdist[:, -1] >= 650,
        near=rawdist[:, -1] < 650,
        undrawn=~held,
        artifact=(motion > np.linalg.norm(delta, axis=-1) + 120).any(1),
        advance=forward > 0.5,
        mismatch=focus != info["raw"][0],
        early=clock < 0.5,
        late=clock >= 0.5,
    )
    return data, u, j, tr, te, X, label, delay, masks, tick


def audit(d, h, grid, z):
    a, j = np.where(z["live"])
    pose = h[z["r"][a], -5:, j, :3]
    travel = np.linalg.norm(np.diff(pose, axis=1), axis=-1)
    mapid = d["map"].to_numpy()[z["r"][a]]
    records = []
    for key, distance in dict(raw=grid[..., 0], opened=z["open"], smooth=z["dist"], alt=z["alt"]).items():
        gap = abs(np.diff(distance[a, :, :, j], axis=2)) - travel[:, None, :]
        for name, mask in dict(all=a >= 0, nuke=mapid == "nuke", rest=mapid != "nuke", T=j < 5, CT=j >= 5).items():
            vals = gap[mask]
            records.append(
                dict(
                    section="variation",
                    scope=name,
                    model=key,
                    n=vals.size,
                    excess120=(vals > 120).sum(),
                    excess300=(vals > 300).sum(),
                    excess99=np.percentile(vals, 99),
                )
            )
    return records


def run():
    d, h, grid, z = prepare()
    records = audit(d, h, grid, z)
    frame, u, j, tr, te, X, label, delay, masks, tick = features(d, h, grid, z)
    y = np.eye(4)[label]
    probs = predict(X, y, tr, te)
    seq = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    masks["first"] = np.isin(np.arange(len(u)), first(u >= 0, seq, tick))
    contrasts = [
        ("line", "raw"),
        ("raw", "opened"),
        ("raw", "smooth"),
        ("opened", "smooth"),
        ("alt", "smooth"),
        ("fixed", "smooth"),
        ("lag", "smooth"),
        ("wrong", "smooth"),
        ("smooth", "project"),
        ("raw", "project"),
        ("raw", "dual"),
        ("dual", "strong"),
        ("dual", "mix"),
        ("strong", "hybrid"),
        ("raw", "strong"),
    ]
    for scope, mask in masks.items():
        for target, classes in dict(joint=None, any=[0, 1, 2], delay=[1, 2], soon=[0]).items():
            if scope not in ("all", "first") and target not in ("joint", "any"):
                continue

            def value(p, sel=mask, tag=classes):
                return p[sel] if tag is None else p[sel][:, tag].sum(1, keepdims=True)

            obs = value(y)
            loss = {key: np.square(value(p) - obs).sum(1) for key, p in probs.items()}
            errors = np.column_stack([loss[a] - loss[b] for a, b in contrasts])
            ci, n, up = estimates(frame.loc[mask], errors)
            for v, (a, b) in enumerate(contrasts):
                records.append(
                    dict(
                        section="score",
                        scope=scope,
                        target=target,
                        model=b,
                        base=a,
                        series=n,
                        n=mask.sum(),
                        total=obs.sum() if classes else None,
                        rate=obs.mean() if classes else None,
                        mean=value(probs[b]).mean() if classes else None,
                        start=loss[a].mean(),
                        brier=loss[b].mean(),
                        gain=errors[:, v].mean(),
                        up=up[v],
                        low=ci[0, v],
                        high=ci[1, v],
                    )
                )
    for key in ("raw", "opened", "smooth", "project", "dual", "strong", "mix"):
        p = probs[key]
        for name, risk, hit in [
            ("any", 1 - p[:, 3], label < 3),
            ("delay", p[:, 1] + p[:, 2], (label > 0) & (label < 3)),
        ]:
            for cutoff in [0.25, 0.50, 0.75]:
                ids = first(risk >= cutoff, seq, tick)
                if not len(ids):
                    continue
                ok = ids[hit[ids]]
                interval, n, _ = estimates(frame.iloc[ids], hit[ids, None].astype(float))
                records.append(
                    dict(
                        section="calls",
                        model=key,
                        target=name,
                        n=len(ids),
                        series=n,
                        threshold=cutoff,
                        total=len(ok),
                        rate=hit[ids].mean(),
                        mean=risk[ids].mean(),
                        low=interval[0, 0],
                        high=interval[1, 0],
                        lead64=(delay[ok] >= 64).sum(),
                        lead128=(delay[ok] >= 128).sum(),
                        median=np.median(delay[ok]) if len(ok) else None,
                    )
                )
                if key == "opened" and name == "delay" and cutoff == 0.5:
                    for select in (ok, ids[~hit[ids]]):
                        if len(select):
                            q = select[(risk[select] - probs["raw"][select, 1:3].sum(1)).argmax()]
                            print(
                                frame.iloc[q][["series", "demo", "round"]].to_dict(),
                                tick[q],
                                j[q],
                                delay[q],
                                risk[q],
                                probs["raw"][q, 1:3].sum(),
                            )
    out = pd.DataFrame(records)
    out.to_csv(OUT / "wakeroute.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.scope == "all") & (out.target == "joint"),
            ["base", "model", "start", "brier", "gain", "low", "high", "up"],
        ]
        .round(6)
        .to_string(index=False)
    )
    print(
        out.loc[
            (out.section == "calls") & out.threshold.eq(0.5),
            ["target", "model", "n", "total", "mean", "rate", "lead64", "lead128"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
