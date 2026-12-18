"""Potential coverage of prior objective areas by both teams at forecast time."""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from forkmix16 import inputs
from forkpath16 import regions
from forkreserve16 import evaluate
from history16 import DEST, OUT, load_forecasts
from risknav16 import centers, masks
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    n = len(load_forecasts()[0])
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    smoke = centers(d, h)
    flash = np.load(OUT / "pastview-local.npz")["flash"][:, -1] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, :, 2] > 0
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    seen = np.zeros((len(d), 2, 10, 4), bool)
    last = None
    for name, tree, _, use, _, groups in regions(d, h, zone, inv):
        if name != last:
            angles = Angles(name, tree)
            last = name
        nodes = tree.data[np.concatenate(groups)] - [0, 0, 14]
        for r in use:
            ids = np.flatnonzero(live[r])
            state = h[r, -1, ids].copy()
            wall, view, turn = masks(angles.scene, state, nodes, scope[r, ids], smoke[r])
            state[:, 3:5] = h[r, -1, peer[r, ids], 3:5]
            alt = masks(angles.scene, state, nodes, scope[r, ids], smoke[r])[1]
            v = np.stack([wall, view, turn, alt], axis=-1)
            v[:, :, 1:] &= ~flash[r, ids, None, None]
            for k, b in enumerate(np.split(v, [len(groups[0])], axis=1)):
                seen[r, k, ids] = b.any(1)
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    order = z[np.arange(len(ix)), :, inv[ix].argmax(1)].argsort(1)
    s = seen[ix[:, None], order]
    assert not (s[..., 1:] & ~s[..., :1]).any()
    base = x["both"]
    rows = []
    design = {"routes": base}
    for j, key in enumerate(["wall", "view", "turn", "peer"]):
        t, ct = s[:, :, :5, j].sum(2), s[:, :, 5:, j].sum(2)
        for i, m in enumerate([t, ct]):
            rows.append(dict(mask=key, team=["T", "CT"][i], near=m[ix < n, 0].sum(), far=m[ix < n, 1].sum()))
        design[key] = np.c_[base, t, ct]
        if j:
            design["ct_" + key] = np.c_[base, ct]
    pd.DataFrame(rows).to_csv(OUT / "forkwatchaudit.csv", index=False)
    return ix, design


if __name__ == "__main__":
    evaluate(
        design, [("peer", "view"), ("turn", "view"), ("ct_peer", "ct_view"), ("ct_turn", "ct_view")], "forkwatch.csv"
    )
