"""Forecast CT movement toward the current T carrier's nearer radar site.

Development only. Spectator knows both teams' geometry. No eventual plant
is used to choose a site. Outcomes use a +128 tick endpoint and directed
navigation distances with line fallback. A shift must beat the alternate
site's progress, include actual displacement and pass the jump check below.
No rounds are selected by future survival. Start is less than 60 units of
path length over the previous second. Ranking asks which CT moves, given at
least one in the subset moves. All candidates enter probability scores.
Latest step per half second and interpolated radius, proximity to gunfire
at cutoff and estimated sight describe possible stimuli, not perception.
Squad includes prior and latest team totals in every cue ablation.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplanehold16 import transfer
from gapradar16 import graph, sites
from gapsitegrid16 import routes
from history16 import OUT, development, folds, load_forecasts
from rotatecall16 import anchors, future
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def geometry(d, h, r):
    with np.load(OUT / "radargrid-local.npz") as grid:
        dist = grid["dist"][r]
        nav = grid["nav"][r]
        live = grid["live"][r]
        np.testing.assert_array_equal(live, h[r, -1, :, 5] > 0)
        np.testing.assert_array_equal(grid["lags"], [128, 96, 64, 32, 0])
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :5, 0].argmax(1)
    seq = np.arange(len(r))
    target = dist[seq, :, -1, carrier, 0].argmin(1)
    order = np.c_[target, 1 - target]
    relative = dist[seq[:, None], order]
    good = nav[seq[:, None], order]
    return live, carrier, target, relative, good


def outcome(d, h, r, i, j, target, dist, nav):
    # Separate endpoint computation to prevent future information entering inputs.
    after = future(d, h, r)
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    later = np.zeros((len(r), 2, 5, 2))
    ok = np.zeros((len(r), 2, 5), bool)
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{m}.json")
        xyz = np.concatenate([h[r[ix], -1, 5:, :3], after[ix, :, :3]], axis=1)
        for site, roots in enumerate(sites(m, tree.data, info["de_" + m])):
            val, valid = routes(tree, adj, roots, xyz)
            rel = (target[ix] != site).astype(int)
            present = h[r[ix], -1, 5:, 5] > 0
            np.testing.assert_array_equal(val[:, :5].astype("f")[present], dist[ix, rel, -1, 5:][present])
            later[ix, rel] = val[:, 5:]
            ok[ix, rel] = valid[:, 5:]
    k = j - 5
    alive = after[i, k, 3] > 0
    displacement = np.linalg.norm(after[i, k, :3] - h[r[i], -1, j, :3], axis=1)
    progress = dist[i, :, -1, j] - later[i, :, k]
    matched = (ok[i, :, k] & nav[i, :, -1, j]).all(1)
    # Both sites use direct displacement if either endpoint lacks route support.
    delta = np.where(matched[:, None], progress[:, :, 0], progress[:, :, 1])
    raw = alive & (delta[:, 0] >= 150) & (delta[:, 0] - delta[:, 1] >= 175)
    # Guard against snapping to another floor or a one-way shortcut.
    moved = displacement >= 150
    huge = (abs(delta) > np.minimum(700, 2 * displacement + 90)[:, None]).any(1)
    y = raw & moved & ~huge
    return y, raw, raw & ~moved, raw & moved & huge, ~matched & alive


def cues(h, r, live, route, near):
    with np.load(OUT / "demosound-local.npz") as f:
        events = f["events"][r, -4:, :5, 1]
    frac = events[:, :, :, 1, None, None] / 32
    listeners = h[r, -4:, None, 5:, :3] * (1 - frac) + h[r, -5:-1, None, 5:, :3] * frac
    in_range = np.linalg.norm(listeners - events[:, :, :, None, 3:], axis=4) <= events[:, :, :, 2, None]
    step = (in_range & (events[:, :, :, 0, None] > 0)).transpose(0, 1, 3, 2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r] > 0
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -4:, 5:, :5]
    toward = np.exp(-route[:, 0, -1, :5] / 1000)

    def block(sl):
        shot = fire[:, sl, :5].any(1)
        own = fire[:, sl, 5:].any(1)
        heard = step[:, sl].any(1) * live[:, None, :5]
        gun = near * shot[:, None]
        glance = sight[:, sl].any(1) * live[:, None, :5]
        parts = []
        for q in [heard, gun, glance]:
            parts.extend([q.sum(2), (q * toward[:, None]).sum(2)])
        local = np.stack([*parts, own], 2)
        totals = np.c_[(local * live[:, 5:, None]).sum(1), shot.sum(1)]
        return local, totals

    return block(slice(-2, None)), block(slice(None, -2))


def design(d, h):
    r = anchors(h)
    live, carrier, target, dist, nav = geometry(d, h, r)
    i, k = np.where(live[:, 5:])
    j = k + 5
    route = dist[..., 0]
    hist = route[i, :, :, j]
    relative = dist[i, :, :, j, 1]
    start_pos = h[r[i], -5:, j, :3]
    stride = np.linalg.norm(np.diff(start_pos, axis=1), axis=2)
    start = stride[:, -2:].sum(1) < 60
    far = hist[:, 0, -1] > hist[:, 1, -1]
    pos = h[r, -1, :, :3]
    near = np.exp(-np.linalg.norm(pos[:, 5:, None] - pos[:, None, :5], axis=3) / 800) * live[:, None, :5]
    aim = np.exp(-degrees(h[r, -1])[:, 5:, :5] / 15) * live[:, None, :5]
    close = (route[:, 0, -3, 5:] - route[:, 0, -1, 5:]).clip(-250, 250) * live[:, 5:]
    rank = ((route[i, 0, -1, 5:] < hist[:, 0, -1, None]) & live[i, 5:]).sum(1)
    ownstep = np.load(OUT / "demosound-local.npz")["events"][r[i], -2:, j, 1, 0] > 0
    move = np.c_[
        d.seconds.to_numpy()[r[i]],
        live[i, 5:].sum(1),
        live[i, :5].sum(1),
        rank,
        start,
        far,
        nav[i, :, -1, j],
        hist[:, :, -1],
        relative[:, :, -1],
        -np.diff(hist, axis=2).clip(-200, 200).reshape(len(i), -1),
        -np.diff(relative, axis=2).reshape(len(i), -1),
        stride,
        close.sum(1)[i],
        ownstep,
        h[r[i], -1, j, 5],
        h[r[i], -1, j, 7],
        h[r[i], -1, j, 11],
        route[i, :, -1, carrier[i]],
        near[i, k, carrier[i]],
        near[i, k].max(1),
        near[i, k].sum(1),
        aim[i, k].max(1),
        (aim[i, k] * near[i, k]).max(1),
    ]
    (now, total), (prior, prior_total) = cues(h, r, live, route, near)
    group = np.c_[move, total[i], prior_total[i]]
    current = now[i, k]
    peer = peer_index(live)[i, j] - 5
    assert (peer != k).all()
    forms = dict(
        move=move,
        squad=group,
        actual=np.c_[group, current],
        wrong=np.c_[group, now[i, peer]],
        lag=np.c_[group, prior[i, k]],
        no_steps=np.c_[group, current[:, 2:]],
        no_fire=np.c_[group, current[:, [0, 1, 4, 5]]],
        no_sight=np.c_[group, current[:, [0, 1, 2, 3, 6]]],
        no_enemy_fire=np.c_[group, current[:, [0, 1, 4, 5, 6]]],
    )
    assert all(np.isfinite(x).all() for x in forms.values())
    y, raw, stationary, jump, fallback = outcome(d, h, r, i, j, target, dist, nav)
    return dict(
        r=r[i],
        j=j,
        target=target[i],
        start=start,
        far=far,
        y=y,
        raw=raw,
        stationary=stationary,
        jump=jump,
        fallback=fallback,
    ), forms


def bootstrap(d, r):
    g = pd.factorize(d.series.iloc[r])[0]
    m = g.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    mass = boot @ np.bincount(g)

    def stats(delta):
        by = np.bincount(g, delta)
        lo, hi = np.quantile(boot @ by / mass, [0.025, 0.975])
        return dict(gain=delta.mean(), low=lo, high=hi, improved=(by > 0).sum(), series=m)

    return stats


def evaluate(d, data, pred, split, rows):
    r, y, start, far = [data[k] for k in ("r", "y", "start", "far")]
    nuke = d["map"].to_numpy()[r] == "nuke"
    for scope, mask in dict(
        all=r >= 0,
        nuke=nuke,
        others=~nuke,
        start=start,
        far=far,
        start_far=start & far,
        start_other=start & ~nuke,
        start_nuke=start & nuke,
    ).items():
        if not mask.any():
            continue
        group = r[mask]
        truth = y[mask]
        diff = bootstrap(d, group)
        ix, loc = np.unique(group, return_index=True)
        yes = np.maximum.reduceat(truth, loc)
        if not yes.any():
            continue
        rank = bootstrap(d, ix[yes])
        contested = (~np.minimum.reduceat(truth, loc))[yes]
        top = {}
        for key, p in pred.items():
            order = np.lexsort((-p[mask], group))
            top[key] = truth[order[loc]][yes].astype(float)
        for model, ref in [("move", "move"), ("squad", "move"), *[("actual", k) for k in pred if k != "actual"]]:
            err = (truth - pred[model][mask]) ** 2
            change = (truth - pred[ref][mask]) ** 2 - err
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    model=model,
                    ref=ref,
                    n=len(group),
                    events=truth.sum(),
                    anchors=len(ix),
                    positive_anchors=yes.sum(),
                    raw=data["raw"][mask].sum(),
                    stationary=data["stationary"][mask].sum(),
                    jump=data["jump"][mask].sum(),
                    fallback=data["fallback"][mask].sum(),
                    rate=truth.mean(),
                    forecast=pred[model][mask].mean(),
                    brier=err.mean(),
                    **diff(change),
                    gain_events=(truth * change).mean(),
                    gain_nonevents=(~truth * change).mean(),
                    gain_raw=(
                        (data["raw"][mask] - pred[ref][mask]) ** 2 - (data["raw"][mask] - pred[model][mask]) ** 2
                    ).mean(),
                    contested=contested.sum(),
                    contested_top1=top[model][contested].mean() if contested.any() else np.nan,
                    contested_gain=(top[model] - top[ref])[contested].mean() if contested.any() else np.nan,
                    top1=top[model].mean(),
                    **{"rank_" + k: v for k, v in rank(top[model] - top[ref]).items()},
                )
            )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    data, forms = design(d, h)
    r, y = data["r"], data["y"]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for key, x in forms.items():
                sc = StandardScaler()
                fit = LogisticRegression(C=0.03, max_iter=300).fit(sc.fit_transform(x[a]), y[a])
                assert fit.n_iter_.max() < 300 and np.isnan(pred[key][b]).all()
                pred[key][b] = fit.predict_proba(sc.transform(x[b]))[:, 1]
        assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
        held = {k: v[test] for k, v in data.items()}
        scores = {k: v[test] for k, v in pred.items()}
        np.savez_compressed(OUT / f"rotateroute-{split}-local.npz", **held, **scores)
        evaluate(d, held, scores, split, rows)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotateroute.csv", index=False)
    print(out.query("scope=='all' and model=='actual'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
