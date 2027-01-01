"""Plant destination after the unique opening death. Development spectator only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gapradar16 import graph, sites
from history16 import DEST
from scipy.spatial import cKDTree
from worldchaincarrier16 import possession
from worldpreaim16 import ROOT
from worldrelayduel16 import choose
from worldrelayimpact16 import OUT, data, inputs
from worldsiteaccess16 import distances


def labels(d, home):
    event = np.empty((len(d), 4))
    for (series, demo), g in d.groupby(["series", "demo"]):
        key = f"{series}_{demo}"
        value = np.load(DEST / "clock_local" / f"{key}.npy")[g["round"].to_numpy() - 1]
        event[g.index] = value
        with np.load(ROOT / f"{key}.npz") as z:
            left = z["remaining"][g.row.to_numpy()]
        lead = value[:, 0] - g.age.to_numpy() * 64
        assert ((~np.isfinite(lead)) | ((lead > 0) & (lead <= left))).all()
    plant = np.isfinite(event[:, 0])
    code = np.zeros(len(d), int)
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    for name, ix in d.groupby("map").indices.items():
        ix = ix[plant[ix]]
        tree, _ = graph(folder / "navs" / f"de_{name}.json")
        gap = np.column_stack(
            [cKDTree(tree.data[r]).query(event[ix, 1:])[0] for r in sites(name, tree.data, info["de_" + name])]
        )
        print(name, len(ix), round(gap.min(1).max()), round(np.abs(gap[:, 0] - gap[:, 1]).min()))
        assert (gap.min(1) < 300).all() and (np.abs(gap[:, 0] - gap[:, 1]) > 1).all()
        code[ix] = 1 + (gap.argmin(1) != home[ix])
    assert np.array_equal(code > 0, plant)
    return code, event[:, 0] / 64 - d.age.to_numpy()


def build(extension=None):
    obs = inputs()
    d, state, real, _, _, _ = data(obs)
    x = obs[1]
    n = len(d)
    t = np.arange(n)
    k = d.k.to_numpy()
    route, _ = distances(d, x)
    home = route[:, :5].max(1).argmax(1)
    c4 = possession(d.assign(kill_row=d.key, kill_tick=d.tick, fallen=d.v), k, x)
    live = (x[:, :, 5] > 0) & (np.arange(10) < 5)
    assert not (c4 & ~live).any()
    has = c4.any(1)
    actor = c4.argmax(1)
    peer = rotate(live)[t, actor]
    assert (actor[has] != peer[has]).all()

    def carrier(slot):
        return np.c_[route[t, slot, home], route[t, slot, 1 - home]] * has[:, None]

    guards = route[:, 5:].copy()
    ct = k >= 5
    guards[t[ct], k[ct] - 5] = 0

    def pressure(site):
        return np.sort(route[t, :5, site], axis=1)[:, -2:]

    base = np.c_[np.full(n, 4), state, real[:, 9], has]
    blocks = [
        base,
        np.c_[pressure(home), pressure(1 - home)],
        carrier(actor),
        carrier(peer),
        guards[t, :, home].max(1)[:, None],
        guards[t, :, 1 - home].max(1)[:, None],
    ]
    names = ["base", "attack", "carrier", "peer", "near", "opposite", "both"]
    flags = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 0, 1, 0, 0],
            [1, 1, 1, 0, 1, 0],
            [1, 1, 1, 0, 0, 1],
            [1, 1, 1, 0, 1, 1],
        ]
    )
    masks = np.repeat(flags, [v.shape[1] for v in blocks], axis=1)
    z = np.column_stack(blocks)
    if extension is not None:
        z, names, masks = extension(d, x, route, home, c4, z[:, masks[-1].astype(bool)])
    code, lead = labels(d, home)
    print("carried", has.sum(), "classes", np.bincount(code))
    return d, z, names, masks, code, lead


def run(extension=None):
    d, z, names, masks, code, lead = build(extension)
    n = len(d)
    y = np.eye(3)[code]
    features = (z[:, None, None, :] * np.eye(3)[None, :, :, None]).reshape(n, 3, -1)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(n))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
                assert held.isdisjoint(teams[tr].explode())
            assert not np.isin(s[tr], s[te]).any()
            splits.append((tr, te))
        pred = choose(features, np.ones_like(y, bool), np.ones(n, bool), y, np.ones(n), splits, np.tile(masks, (1, 3)))
        loss = ((pred - y) ** 2).sum(2)
        for j, name in enumerate(names):
            ref = (
                ["base", "base", "attack", "carrier", "carrier", "carrier", "carrier"][j]
                if extension is None
                else names[0]
            )
            diff = loss[j] - loss[names.index(ref)]
            lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
            p = pred[j, :, 1:]
            call = p.max(1) >= 0.5
            right = call & (p.argmax(1) + 1 == code)
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=ref,
                    n=n,
                    near=sum(code == 1),
                    opposite=sum(code == 2),
                    brier=loss[j].mean(),
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    far_brier=((p[:, 1] - (code == 2)) ** 2).mean(),
                    calls=sum(call),
                    expected=p[call].max(1).sum(),
                    hits=sum(right),
                    far_calls_25=sum(p[:, 1] >= 0.25),
                    far_hits_25=sum((p[:, 1] >= 0.25) & (code == 2)),
                    far_expected_25=p[p[:, 1] >= 0.25, 1].sum(),
                    no_plant_brier=((pred[j, :, 0] - y[:, 0]) ** 2).mean(),
                    near_brier=((p[:, 0] - y[:, 1]) ** 2).mean(),
                    far_hits=sum(right & (code == 2)),
                    false20=20 * sum(call & ~right) / n,
                    seconds=np.median(lead[right]),
                )
            )
        print(pd.DataFrame(rows[-len(names) :]).to_string(index=False))
    file = "worldrelayplant16_scores.csv" if extension is None else "worldrelaydrift16_scores.csv"
    pd.DataFrame(rows).to_csv(OUT / file, index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
