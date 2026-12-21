"""Marginalize the first fast C4 receiver before forecasting progress.

Use every eligible living-player release. Train on the realized branch
in the training series only and evaluate all branches in the held series.
A fixed direct model receives the same team state and release cues.
Transport means reaching a plant or having a living carrier at five
seconds who is >=200 route units closer to a site than at release.
Map-only directed paths use a line fallback. Development spectator test.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import DEST, OUT, development, folds, load_forecasts
from pairpaths16 import graph
from recoverrace16 import binary
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tosschoice16 import inputs, labels, releases


def paths(d, r, xyz):
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    length = np.zeros((len(r), 2, *xyz.shape[1:-1]))
    for m, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        for k, regions in enumerate(sites(m, tree.data, info["de_" + m])):
            length[ix, k] = routes(tree, adj, regions, xyz[ix])[0][..., 0]
    return length


def features(d, r, x, c, t, live, ok):
    base, player = inputs(x, c, t, live, ok)
    i = np.arange(len(r))
    path = paths(d, r, x[:, [1, 3], :, :3])
    dist = path[:, :, 1]
    near = np.exp(-dist / 850) * live[:, None]
    attack = near[:, :, :5].sum(2)
    guard = near[:, :, 5:].sum(2)
    area = near[i, :, c]
    origin = dist[i, :, c].min(1)
    stats = x[:, -1, :, 5:8] * live[:, :, None]
    local = np.c_[
        base["clock"],
        stats[:, :5].sum(1) - stats[:, 5:].sum(1),
        origin,
        area.max(1),
        area.min(1),
        attack.max(1),
        guard.max(1),
        (attack - guard).max(1),
        (area * attack).sum(1),
        (area * guard).sum(1),
    ]
    select = near[:, :, :5].transpose(0, 2, 1)
    progress = ((path[:, :, 0] - dist) / 125).clip(-1, 1)[:, :, :5].transpose(0, 2, 1)
    forward = player["release"][:, :, 5]
    motion = (progress * select).sum(2)
    role = (
        np.stack(
            [
                select.max(2),
                (select * guard[:, None]).sum(2),
                (select * attack[:, None]).sum(2),
                motion,
                x[:, -1, :5, 5] / 100,
                player["distance"][:, :, 1],
            ],
            axis=2,
        )
        * ok[:, :, None]
    )
    # Both direct and branched fits see the nearest and best-aligned candidates.
    closest = player["distance"][:, :, 1].argmax(1)
    aligned = forward.argmax(1)
    direct = np.c_[local, base["release"][:, 6:], role[i, closest], role[i, aligned]]
    return local, direct, role, origin


def outcomes(d, r, tick, t, c, origin):
    with np.load(OUT / "tossfuture-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        assert z["delays"][-1] == 320
        endpoint = z["after"][:, -1]
        hold = z["carrier"][:, -1]
    plant = np.full(len(r), np.inf)
    for (s, m), ix in d.iloc[r].groupby(["series", "demo"]).indices.items():
        table = np.load(DEST / "clock_local" / f"{s}_{m}.npy")
        dt = table[d["round"].to_numpy()[r[ix]] - 1, 0] / 64 - t[ix]
        plant[ix] = np.where(dt > 0, dt, np.inf)
    distance = paths(d, r, endpoint[:, :, :3]).min(1)
    target = hold.any(1) & ((hold * distance).sum(1) <= origin - 200)
    another = (hold & (np.arange(10) != c[:, None])).any(1)
    return dict(possession=another, progress=target | (plant <= 5), plant=plant <= 20, win=d.win.to_numpy()[r])


def value(x, y, q, a, b, role=None):
    cols = np.zeros((len(x), 6, 1 if role is None else 1 + role.shape[-1]))
    cols[:, 1:, 0] = 1
    if role is not None:
        cols[:, 1:, 1:] = role
    data = np.concatenate([np.broadcast_to(x[:, None], (len(x), 6, x.shape[1])), cols], axis=2)
    train = data[np.flatnonzero(a), q[a]]
    sc = StandardScaler().fit(train)
    model = LogisticRegression(C=0.04, max_iter=300).fit(sc.transform(train), y[a])
    assert model.n_iter_.max() < 300
    return model.predict_proba(sc.transform(data[b].reshape(-1, data.shape[-1])))[:, 1].reshape(-1, 6)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, x, c, t, live, ok = releases()
    base, direct, role, origin = features(d, r, x, c, t, live, ok)
    y, _, p = labels()
    q = np.where(y, 1 + p, 0)
    truths = outcomes(d, r, tick, t, c, origin)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        sets = list(transfer(d, n) if split == "extra" else folds(d, split == "maps"))
        with np.load(OUT / f"tosschoice-{split}-local.npz") as z:
            np.testing.assert_array_equal((idx, tick[use]), (z["r"], z["tick"]))
            prob = {k: z[k] for k in ("distance", "release", "move", "lag", "other_move")}
        prob["equal"] = np.c_[
            prob["move"][:, 0], ok[use] * (1 - prob["move"][:, :1]) / ok[use].sum(1, keepdims=True).clip(min=1)
        ]
        np.testing.assert_allclose(prob["equal"].sum(1), 1)
        saved = {}
        for task, label in truths.items():
            plain = np.full(len(r), np.nan)
            full = np.full(len(r), np.nan)
            event = np.full((len(r), 6), np.nan)
            namevalue = np.full((len(r), 6), np.nan)
            for _, m, tr, te in sets:
                assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                assert not m or m not in set(d["map"].iloc[tr])
                a, b = np.isin(r, tr), np.isin(r, te)
                if not b.any():
                    continue
                assert np.isnan(full[b]).all()
                plain[b] = binary(base, label, a, b)
                full[b] = binary(direct, label, a, b)
                event[b] = value(direct, label, q, a, b)
                namevalue[b] = value(direct, label, q, a, b, role)
            pred = dict(state=plain[use], direct=full[use], transfer=(prob["move"] * event[use]).sum(1))
            pred.update({k: (v * namevalue[use]).sum(1) for k, v in prob.items()})
            assert all(np.isfinite(v).all() for v in pred.values())
            saved.update({task + "_" + k: v for k, v in pred.items()})
            for scope, sel in dict(all=idx >= 0, later=t[use] > 10).items():
                truth = label[use][sel]
                diff = setup(d, idx[sel])
                loss = {k: (v[sel] - truth) ** 2 for k, v in pred.items()}
                for k, v in pred.items():
                    row = dict(
                        split=split,
                        scope=scope,
                        task=task,
                        model=k,
                        n=sel.sum(),
                        events=truth.sum(),
                        rate=truth.mean(),
                        forecast=v[sel].mean(),
                        brier=loss[k].mean(),
                    )
                    for ref in ("state", "direct", "transfer", "equal", "distance"):
                        row.update({ref + "_" + a: b for a, b in diff(loss[ref] - loss[k]).items()})
                    rows.append(row)
        np.savez_compressed(OUT / f"tossvalue-{split}-local.npz", r=idx, tick=tick[use], **saved)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tossvalue.csv", index=False)
    print(out.query("scope=='all' and model=='move'").iloc[:, :16].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
