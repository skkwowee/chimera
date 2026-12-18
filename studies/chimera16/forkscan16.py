"""Sample prior objective coverage using only living defenders at cutoff."""

import numpy as np
from forkangle16 import Angles
from forkpath16 import regions
from history16 import DEST, OUT, development
from risknav16 import centers, masks
from smokerays16 import crosses


def main():
    d, h, _, _ = development()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r").astype(bool)
    past = np.load(OUT / "pastview-local.npz")
    flash = past["flash"] > 0
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[..., 2] > 0
    live = h[:, -1, 5:, 5] > 0
    times = [-5, -3, -1]
    smoke = [centers(d.assign(seconds=d.seconds - lag), h) for lag in [2, 1, 0]]
    for t, k in enumerate(times):
        a = np.stack(
            [
                crosses(frame, pts) if pts else np.zeros((10, 10), bool)
                for frame, pts in zip(h[:, k], smoke[t], strict=True)
            ]
        )
        np.testing.assert_array_equal(a, past["smoke"][:, k] > 0)
    seen = np.zeros((len(d), 2, 4, 5), bool)
    cross = np.zeros((len(d), 2, 3, 2), bool)
    last = None
    for name, tree, _, use, _, groups in regions(d, h, zone, inv):
        if name != last:
            angles = Angles(name, tree)
            last = name
            print(name, flush=True)
        nodes = tree.data[np.concatenate(groups)] - [0, 0, 14]
        for r in use:
            ids = np.flatnonzero(live[r]) + 5
            if not len(ids):
                continue
            for t, k in enumerate(times + [-1]):
                state = h[r, k, ids].copy()
                assert (state[:, 5] > 0).all()
                if t == 3:
                    state[:, 3:5] = h[r, -3, ids, 3:5]
                view = masks(angles.scene, state, nodes, scope[r, k, ids], smoke[min(t, 2)][r])[1]
                view &= ~flash[r, k, ids, None]
                for j, b in enumerate(np.split(view, [len(groups[0])], axis=1)):
                    seen[r, j, t, ids - 5] = b.any(1)
                    if t == 3:
                        continue
                    double = np.flatnonzero(b.sum(0) >= 2)
                    if not len(double):
                        continue
                    cross[r, j, t, 0] = True
                    for q in double:
                        v = state[b[:, q], :2] - tree.data[groups[j][q], :2]
                        v = v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-6)
                        if (v @ v.T).min() <= np.cos(np.pi / 4):
                            cross[r, j, t, 1] = True
                            break
    np.savez(OUT / "forkscan-local.npz", seen=seen, cross=cross)


if __name__ == "__main__":
    main()
