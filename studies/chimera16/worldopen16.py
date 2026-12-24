"""Ten-live scheduled preplant development grid, first firearm kill and immediate reply."""

import argparse

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from havengrid16 import I, J
from history16 import OUT, development
from oaknet16 import read
from worldnet16 import fit


def load(split):
    d = development()[0]
    z = read()
    m = z["live"].all(1)
    n = m.sum()
    r = z["r"][m]
    g = z["group"][m]
    meta = d.groupby(["series", "demo", "round"]).first().reset_index()
    np.testing.assert_array_equal(meta.series.to_numpy()[g], d.series.to_numpy()[r])
    np.testing.assert_array_equal(g, d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r])
    win = z["target"][m] % 2
    np.testing.assert_array_equal(win, d.win.to_numpy()[r])
    with np.load(OUT / "islegrid-local.npz") as f:
        for k in ["r", split + "_train", split + "_test"]:
            np.testing.assert_array_equal(z[k], f[k])
        assert f["valid"][m].all()
        pos = f["pos"][m]
        delay = f["delay"][m]
        reply = f["reply"][m]
        edge = np.zeros((n, 10, 10, 39), "f")
        edge[:, I, J] = np.concatenate([f["base"][m], f["front"][m]], 2)
    assert np.array_equal(5 * I + J % 5, np.arange(50))
    x = np.concatenate([z["base"][m], z["crowd"][m], z["carrier"][m, :, None]], 2)
    h = np.concatenate([z["move"][m], z["action"][m]], 2).clip(-4, 4)
    y = np.zeros((n, 2, 10, 6), "f")
    for k in range(2):
        for channel, event in enumerate([1, 0, 2]):
            ok = delay[:, event] <= ([96, 160, 160][channel] * (k + 1))
            assert (pos[ok, event] < 50).all()
            y[ok, k, I[pos[ok, event]], 2 * channel] = 1
            y[ok, k, J[pos[ok, event]], 2 * channel + 1] = 1
    hit = pos[:, 0] < 50
    pairs = np.zeros((n, 51, 4), "f")
    pairs[np.arange(n), pos[:, 0], 0] = 1
    pairs[hit, pos[hit, 0], 1:] = np.c_[reply[hit] == 1, reply[hit] >= 2, reply[hit] == 2]
    arrays = (x, h, edge, z["live"][m], z["context"][m], y, np.ones_like(y, bool), win)
    assert all(np.isfinite(a).all() for a in arrays)
    tr = z[split + "_train"][:, m]
    test = z[split + "_test"][:, m]
    use = test.any(0)
    assert (test.sum(0) <= 1).all() and not (tr & test).any()
    _, i, rev = np.unique(g, return_index=True, return_inverse=True)
    for a in [tr, test]:
        assert (a[:, i[rev]] == a).all()
    print(split, n, use.sum(), len(np.unique(g[use])), hit[use].sum(), (reply[use] == 2).sum(), flush=True)
    return meta, g, arrays, pairs, (tr, test.argmax(0)), use


def main(split):
    meta, g, arrays, pairs, folds, use = load(split)
    win = arrays[-1]
    results = {}
    exchanges = {}
    for mode in ["direct", "world", "directed", "wrong", "swap", "disconnected"]:
        truth = pairs if mode in ["directed", "wrong", "swap", "disconnected"] else None
        p = np.mean([fit(arrays, g, folds, mode, seed, pairs=truth) for seed in (17, 43)], 0)
        results[mode] = ((p[:, 0] - win) ** 2)[:, None]
        if truth is not None:
            seq = p[:, 1:].reshape(truth.shape)
            mass = seq[:, :, 0]
            race = ((mass - pairs[:, :, 0]) ** 2).sum(1)
            pred = (mass[:, :, None] * seq[:, :, 1:]).sum(1)
            exchanges[mode] = np.c_[race, (pred - pairs[:, :, 1:].sum(1)) ** 2]
        print(mode, flush=True)
    rows = []
    for table, names in [(results, ["win"]), (exchanges, ["opening", "same_side", "counter", "trade"])]:
        compare(
            rows, meta, g, use, 320, "ten", split, table, [("directed", k) for k in table if k != "directed"], names
        )
    frame = pd.DataFrame(rows)
    print(frame.head(13).to_string(index=False))
    frame.to_csv(OUT / f"worldopen16_{split}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["strict", "teams", "maps"], default="teams")
    main(**vars(p.parse_args()))
