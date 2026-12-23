"""Site access and concentration before and after an exchange.
Current and previous poses are inputs. Endpoints are labels only."""

import numpy as np
from crocoitebuysite16 import approach
from crocoiteeuclasecoverlabel16 import FILE as LABEL
from crocoiteeuclasecoverlabel16 import ROOT, sample
from crocoiteeuclaseray16 import FILE as RAYS
from crocoiteeuclaseray16 import grid
from crocoitephenakiteroll16 import RAW, development

FILE = ROOT / "crocoiteeuclasecoverroute-local.npz"


def main():
    z = sample()
    d = development()[0]
    s, q, j, path = grid(z)
    with np.load(RAW) as b, np.load(RAYS) as f, np.load(LABEL) as a:
        for name, k in (("q", q), ("j", j), ("s", s)):
            np.testing.assert_array_equal(f[name], k)
        end = b["x"][q, 4 * j + 8]
        now = path[:, -1]
        np.testing.assert_array_equal(now, f["now"])
        k = np.searchsorted(q * 4 + j, a["q"] * 4 + a["j"])
        u = a["u"]
        np.testing.assert_array_equal(q[k] * 4 + j[k], a["q"] * 4 + a["j"])
        np.testing.assert_array_equal(np.stack(np.where(now[:, :, 5] > 0)), np.stack([k, u]))
    mid = path[:, 2]
    projected = now.copy()
    delta = now[:, :, :2] - mid[:, :, :2]
    projected[:, :, :2] += delta * np.minimum(3, 192 / np.linalg.norm(delta, axis=2, keepdims=True).clip(1))
    all_x = np.stack([path[:, 0], mid, now, projected, end], 1)
    x = all_x.reshape(-1, 10, 15)
    active = x[:, :, 5] > 0
    a = approach(d, dict(r=np.repeat(z["r"][s[q]], 5), x=np.stack([x, x], axis=1), live=active))
    route = a.reshape(len(q), 5, 10, 2, 2).astype("f")
    assert np.isfinite(route).all()
    print(route.mean((0, 2, 3)), flush=True)
    np.savez(FILE, s=s, q=q, j=j, k=k, u=u, route=route, hp=all_x[:, :, :, 5])


if __name__ == "__main__":
    main()
