"""Allocate each side's route control by averaging every within-team arrival order."""

import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from createdspace16 import routes
from history16 import OUT, development, load_forecasts
from pairpaths16 import graph
from scipy.special import expit
from territory16 import anchors


def allocate(v):
    # Descending ranks. Each successive increment belongs to the first k players equally.
    order = np.argsort(-v, axis=-2)
    ranked = np.take_along_axis(v, order, axis=-2)
    pieces = -np.diff(ranked, axis=-2, append=0.0) / np.arange(1, 6)[:, None]
    result = np.empty_like(pieces)
    np.put_along_axis(result, order, pieces[..., ::-1, :].cumsum(-2)[..., ::-1, :], axis=-2)
    return result


def check():
    v = np.random.default_rng(164).integers(0, 5, size=(8, 5, 11)) / 4
    v[:, 2] = 0
    exact = np.zeros_like(v)
    for perm in permutations(range(5)):
        best = 0
        for k in perm:
            exact[:, k] += np.maximum(v[:, k] - best, 0) / 120
            best = np.maximum(best, v[:, k])
    np.testing.assert_allclose(allocate(v), exact, atol=1e-12)
    np.testing.assert_array_equal(allocate(v)[:, 2], 0)


def main():
    check()
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    checks = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    live = h[:, -1, :, 5] > 0
    out = np.full((len(h), 3, 10), np.nan)
    for name, ix in d.groupby("map").indices.items():
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checks[name]["sha256"]
        tree, adj = graph(path)
        pts, table, central = anchors(tree, adj, 256)
        for start in range(0, len(ix), 192):
            r = ix[start : start + 192]
            for k, t in enumerate((-9, -5, -1)):
                dist = routes(tree, pts, table, h[r, t, :, :3])
                z = np.where(live[r, :, None], dist, 1e5).reshape(len(r), 2, 5, -1)
                enemy = z.min(2, keepdims=True)[:, ::-1]
                value = expit((enemy - z) / 250)
                out[r, k] = (allocate(value) * central).sum(-1).reshape(len(r), 10)
    assert np.isfinite(out).all() and (out >= 0).all()
    np.testing.assert_allclose(out.sum(2), 1, atol=1e-6)
    np.testing.assert_array_equal(out.transpose(0, 2, 1)[~live], 0)
    cache = np.load(OUT / "territorycheck-local.npz")
    np.testing.assert_allclose(out[:, -1].reshape(len(d), 2, 5).sum(2), cache["val"][:, 2, 0, :, 0], atol=1e-6)
    assert (out[:, -1] >= cache["marginal"] - 1e-6).all()
    np.save(OUT / "controlcredit-local.npy", out)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0].any(1)
    gun = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    rows = []
    for group, mask in [("scored", np.arange(len(h)) < n), ("extra", np.arange(len(h)) >= n)]:
        for key, use in [("step", step), ("gun", gun), ("both", step & gun), ("neither", ~step & ~gun)]:
            ok = use & live & mask[:, None]
            first, prev, cur = out.transpose(0, 2, 1)[ok].T
            rows.append(
                dict(
                    group=group,
                    cue=key,
                    slots=len(cur),
                    credit=cur.mean(),
                    unique=cache["marginal"][ok].mean(),
                    prior=(prev - first).mean(),
                    change=(cur - prev).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "controlcredit.csv", index=False)


if __name__ == "__main__":
    main()
