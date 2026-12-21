"""Development spectator rotation test with a two-second endpoint.
Carrier's currently nearer site by direct distance is the fixed objective.
No plant labels define the target. Dead or ended before +2s counts as failure.
A shift requires >=150 units displacement, >=150 units closer to that site
and >=175 units more progress than to the other site. This can be ordinary
motion. No claim of intent, hearing or actual receipt. Fire uses shooter
proximity at cutoff and own shots. Sight and steps refer to live Ts only.
Ranking uses only anchors with one or more shifts in the respective subset,
while Brier includes every candidate. Slow means prior second progress <50.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapradar16 import graph, sites
from history16 import OUT, development, folds, load_forecasts
from inventory16 import DemoParser, sources
from pacehear16 import signals
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def future(d, h, r):
    """Extract +128 ticks for labels only, checking player alignment."""
    out = OUT / "rotatecall_local"
    out.mkdir(exist_ok=True)
    names = d.series.astype(str) + "/" + d.demo
    result = np.zeros((len(r), 5, 4), float)
    present = np.zeros(len(r), bool)
    for path, name in sources():
        ix = np.flatnonzero(names.iloc[r].to_numpy() == name)
        if not len(ix):
            continue
        rows = r[ix]
        key = name.replace("/", "_")
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        start, end = bounds[d["round"].to_numpy()[rows] - 1].T
        now = start + 64 * d.seconds.to_numpy(int)[rows]
        then = now + 128
        file = out / (key + ".npz")
        if not file.exists():
            z = DemoParser(str(path)).parse_ticks(
                ["team_num", "health", "X", "Y", "Z"], ticks=np.unique(np.r_[start, now, then[then <= end]]).tolist()
            )
            z = z[z.team_num == 3].set_index(["tick", "steamid"])
            data = np.zeros((len(ix), 5, 4))
            for s in np.unique(start):
                ids = sorted(z.loc[s].loc[lambda a: a.health > 0].index)
                assert len(ids) == 5
                subset = np.flatnonzero(start == s)
                hp = z.reindex(pd.MultiIndex.from_product([now[subset], ids])).health.to_numpy().reshape(-1, 5)
                np.testing.assert_array_equal(hp, h[rows[subset], -1, 5:, 5])
                sub = subset[then[subset] <= end[subset]]
                if len(sub):
                    state = z.reindex(pd.MultiIndex.from_product([then[sub], ids]))
                    data[sub] = state[["X", "Y", "Z", "health"]].fillna(0).to_numpy().reshape(-1, 5, 4)
            np.savez_compressed(file, r=rows, data=data)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], rows)
            result[ix] = f["data"]
        present[ix] = True
    assert present.all()
    # This roster check uses future labels only and never selects candidates.
    from defuseaudit16 import round_limits

    stop = round_limits(d)[r]
    when = np.load(OUT / "outcomes-local.npz")["when"][r, 5:]
    expected = (h[r, -1, 5:, 5] > 0) & (stop[:, None] >= 128) & ((when == 0) | (when > 128))
    np.testing.assert_array_equal(result[:, :, 3] > 0, expected)
    return result


def anchors(h):
    live = h[:, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    return np.flatnonzero((inv.sum(1) == 1) & (h[:, -1, 0, 13] == 0) & (live[:, 5:].sum(1) >= 2))


def site_distance(d, h, r, after):
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    dist = np.zeros((len(r), 2, 5, 10))
    later = np.zeros((len(r), 2, 5))
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tree, _ = graph(folder / "navs" / f"de_{name}.json")
        for j, roots in enumerate(sites(name, tree.data, info["de_" + name])):
            site = cKDTree(tree.data[roots])
            dist[ix, j] = site.query(h[r[ix], -5:, :, :3])[0]
            later[ix, j] = site.query(after[ix, :, :3])[0]
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :5, 0].argmax(1)
    closest = dist[np.arange(len(r)), :, -1, carrier].argmin(1)
    idx = np.arange(len(r))[:, None]
    order = np.c_[closest, 1 - closest]
    return dist[idx, order], later[idx, order], carrier


def design(d, h):
    from social16 import peer_index

    r = anchors(h)
    after = future(d, h, r)
    dist, later, carrier = site_distance(d, h, r, after)
    live = h[r, -1, :, 5] > 0
    i, k = np.where(live[:, 5:])
    j = k + 5
    history = dist[i, :, :, j]
    delta = history[:, :, -1] - later[i, :, k]
    displacement = np.linalg.norm(after[i, k, :3] - h[r[i], -1, j, :3], axis=1)
    y = (after[i, k, 3] > 0) & (delta[:, 0] >= 150) & (delta[:, 0] - delta[:, 1] >= 175) & (displacement >= 150)
    motion = h[r[i], -5:, j, :3]
    speed = np.linalg.norm(np.diff(motion, axis=1), axis=2)
    trend = -np.diff(history, axis=2)
    prior = history[:, 0, -3] - history[:, 0, -1]
    position = h[r, -1, :, :3]
    # Omniscient geometry to control for nearby opponents as a common cause.
    separation = np.linalg.norm(position[:, 5:, None] - position[:, None, :5], axis=3)
    near = np.exp(-separation / 800) * live[:, None, :5]
    carrier_dist = dist[np.arange(len(r)), 0, -1, carrier]
    toward = np.exp(-dist[:, 0, -1, :5] / 900)
    base = np.c_[
        d.seconds.to_numpy()[r[i]],
        live[i, :5].sum(1),
        live[i, 5:].sum(1),
        carrier_dist[i],
        history[:, :, -1],
        trend.reshape(len(i), -1),
        speed,
        near[i, k].max(1),
        near[i, k, carrier[i]],
        near[i, k].sum(1),
        h[r[i], -1, j, 5],
        h[r[i], -1, j, 7],
        ((dist[i, 0, -1, 5:] < history[:, 0, -1, None]) & live[i, 5:]).sum(1),
    ]
    from competition16 import degrees

    aim = np.exp(-degrees(h[r, -1])[:, 5:, :5] / 15) * live[:, None, :5]
    base = np.c_[
        base,
        aim[i, k].max(1),
        (aim[i, k] * near[i, k]).max(1),
        h[r[i], -1, j, 11],
        ((dist[:, 0, -3, 5:] - dist[:, 0, -1, 5:]).clip(-250, 250) * live[:, 5:]).sum(1)[i],
    ]
    z = signals(d, h, r[i], j)
    base = np.c_[base, z["own"]]
    with np.load(OUT / "demosound-local.npz") as f:
        events = f["events"][r, -4:, :5, 1]
        available = f["available"][r]
    # Demo-wide availability is diagnostic only and never enters a forecast.
    # Latest recorded step per emitter per half second. Interpolate the CT
    # at emission. No wall or masking model, no inference of actual hearing.
    frac = events[:, :, :, 1, None, None] / 32
    pos = h[r, -4:, None, 5:, :3] * (1 - frac) + h[r, -5:-1, None, 5:, :3] * frac
    within = np.linalg.norm(pos - events[:, :, :, None, 3:], axis=4) <= events[:, :, :, 2, None]
    step = (within & (events[:, :, :, 0, None] > 0) & live[:, None, :5, None]).transpose(0, 1, 3, 2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r] > 0
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -4:, 5:, :5]

    def cues(sl):
        shot = fire[:, sl, :5].any(1)
        gun = near * shot[:, None, :]
        own = fire[:, sl, 5:].any(1)
        glance = sight[:, sl].any(1) * live[:, None, :5]
        heard = step[:, sl].any(1)
        # Calculated at current anchor, not at future plant position.
        local = np.stack(
            [
                heard.sum(2),
                (heard * toward[:, None]).sum(2),
                gun.sum(2),
                (gun * toward[:, None]).sum(2),
                glance.sum(2),
                (glance * toward[:, None]).sum(2),
                own,
            ],
            axis=2,
        )
        squad = np.c_[(local * live[:, 5:, None]).sum(1), shot.sum(1), (shot * toward).sum(1)]
        return local, squad

    now, squad = cues(slice(-2, None))
    old, prior_squad = cues(slice(None, -2))
    peer = peer_index(live)[i, j] - 5
    assert (peer != k).all()
    group = np.c_[base, squad[i], prior_squad[i]]
    current = now[i, k]
    forms = dict(
        move=base,
        squad=group,
        actual=np.c_[group, current],
        wrong=np.c_[group, now[i, peer]],
        lag=np.c_[group, old[i, k]],
        no_steps=np.c_[group, current[:, 2:]],
        no_fire=np.c_[group, current[:, [0, 1, 4, 5]]],
        no_own_fire=np.c_[group, current[:, :6]],
        no_enemy_fire=np.c_[group, current[:, [0, 1, 4, 5, 6]]],
        no_sight=np.c_[group, current[:, [0, 1, 2, 3, 6]]],
    )
    assert all(np.isfinite(x).all() for x in forms.values())
    return r[i], y, forms, prior, available[i], history[:, 0, -1] > history[:, 1, -1]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, y, forms, prior, available, far = design(d, h)
    output = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            for key, x in forms.items():
                sc = StandardScaler()
                model = LogisticRegression(C=0.03, max_iter=300).fit(sc.fit_transform(x[train]), y[train])
                assert model.n_iter_.max() < 300 and np.isnan(pred[key][check]).all()
                pred[key][check] = model.predict_proba(sc.transform(x[check]))[:, 1]
        assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
        for scope, ok in dict(
            all=test,
            with_sound=test & available,
            slow=test & (prior < 50),
            far=test & far,
            slow_far=test & far & (prior < 50),
        ).items():
            rows = r[ok]
            diff = setup(d, rows)
            ix, start = np.unique(rows, return_index=True)
            positives = np.maximum.reduceat(y[ok], start)
            choice = setup(d, ix[positives])
            truth = y[ok]
            top = {}
            for key, p in pred.items():
                ordered = np.lexsort((-p[ok], rows))
                top[key] = truth[ordered[start]][positives].astype(float)
            for key, ref in [
                ("move", "move"),
                ("squad", "move"),
                ("actual", "move"),
                ("actual", "squad"),
                ("actual", "wrong"),
                ("actual", "lag"),
                ("actual", "no_steps"),
                ("actual", "no_fire"),
                ("actual", "no_own_fire"),
                ("actual", "no_enemy_fire"),
                ("actual", "no_sight"),
            ]:
                loss = (truth - pred[key][ok]) ** 2
                delta = (truth - pred[ref][ok]) ** 2 - loss
                output.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=len(rows),
                        events=truth.sum(),
                        rate=truth.mean(),
                        forecast=pred[key][ok].mean(),
                        brier=loss.mean(),
                        **diff(delta),
                        anchors=len(ix),
                        positive_anchors=positives.sum(),
                        top1=top[key].mean(),
                        **{"rank_" + k: v for k, v in choice(top[key] - top[ref]).items()},
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(output)
    out.to_csv(OUT / "rotatecall.csv", index=False)
    print(out.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
