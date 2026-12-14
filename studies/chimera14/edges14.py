"""Two seconds of development-only pair histories using the existing map geometry."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from features14 import HERE, OUT, development

sys.path.insert(0, str(HERE.parent / "chimera13"))
from geometry import graph


def distances(d, h, r):
    reference = json.loads((HERE.parent / "chimera13/geometry.json").read_text())
    out = np.zeros((len(d), 5, 5, 5), dtype=np.float32)
    for name, frame in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == reference[name]["sha256"]
        tree, paths = graph(path)
        ix = frame.index.to_numpy()
        xyz = h[ix, -5:, :, :3]
        error, node = tree.query(xyz)
        route = paths[node[:, :, :5, None], node[:, :, None, 5:]]
        direct = np.linalg.norm(xyz[:, :, :5, None] - xyz[:, :, None, 5:], axis=-1)
        trust = np.isfinite(route) & (error[:, :, :5, None] < 180) & (error[:, :, None, 5:] < 180)
        out[ix] = np.where(trust, np.maximum(route, direct), direct) / 1500
        print(name, len(ix), flush=True)
        del tree, paths
    live = h[:, -5:, :, 5] > 0
    for a, b, matrix in [(slice(0, 5), slice(5, 10), out), (slice(5, 10), slice(0, 5), out.swapaxes(2, 3))]:
        near = np.where(live[:, :, None, b], matrix, 5).min(3).clip(max=3) * live[:, :, a]
        np.testing.assert_allclose(near, r[:, -5:, a, 2], atol=1e-6)
    assert np.isfinite(out).all()
    return out


def features(dist, live):
    # Fixed current rosters avoid discontinuities from players leaving the round.
    valid = live[:, None, :5, None] & live[:, None, None, 5:]
    assert valid.any((2, 3)).all()
    weight = np.exp(-3 * dist) * valid
    parts = []
    for w, active in [(weight, live[:, :5]), (weight.swapaxes(2, 3), live[:, 5:])]:
        # Overlap across each pair of teammates' distance profiles to the opposite side.
        norm = w / np.linalg.norm(w, axis=3, keepdims=True).clip(min=1e-6)
        similarity = norm @ norm.swapaxes(2, 3)
        pair = active[:, None, :, None] & active[:, None, None, :] & ~np.eye(5, dtype=bool)
        overlap = (similarity * pair).sum((2, 3)) / pair.sum((2, 3)).clip(min=1)
        degree = w.sum(3)
        squared = (degree**2).sum(2) / degree.sum(2).clip(min=1e-6) ** 2
        parts.extend([overlap, squared, degree.max(2)])
    parts.extend([weight.sum((2, 3)), weight.max((2, 3))])
    stats = np.stack(parts, -1)
    snapshot = stats[:, -1]
    # Compare the same opposing players across frames, preserving partner assignments.
    delta = weight[:, -1] - weight[:, 0]
    movement = np.stack(
        [
            delta.max((1, 2)),
            delta.min((1, 2)),
            np.abs(delta).sum((1, 2)),
            np.abs(np.diff(weight, axis=1)).sum((1, 2, 3)),
        ],
        1,
    )
    return snapshot.astype(np.float32), np.column_stack([stats[:, -1] - stats[:, 0], stats.std(1), movement]).astype(
        np.float32
    )


if __name__ == "__main__":
    d, h, r, _ = development()
    path = OUT / "edges.npy"
    if not path.exists():
        data = distances(d, h, r)
        tmp = OUT / "edges.tmp.npy"
        np.save(tmp, data)
        tmp.replace(path)
    data = np.load(path)
    assert data.shape == (len(d), 5, 5, 5)
    print("verified", data.shape)
