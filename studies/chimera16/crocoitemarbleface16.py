"""Compare measured movement and gaze relative to local exits."""

import numpy as np
from crocoitemarblenet16 import FILE as BASE
from crocoitemarblenet16 import (
    GRID,
    ROOT,
    ROUTE,
    build,
    development,
    fit,
    forward,
    g,
    rotate,
    sample,
    torch,
)
from crocoitemarblepath16 import FILE as PATH

FILE = ROOT / "crocoitemarbleface-local.npz"


def heading(z, s, direction, live, mode):
    x = z["x"][s, 8]
    i = np.arange(len(s))[:, None]
    perm = rotate(live)
    dirs = direction.copy()
    if mode == "line":
        dirs[:, :, :, :3] = dirs[:, :, :, 3:4]
    if mode == "route":
        dirs[:, :, :, 3] = dirs[:, :, :, 1]
    if mode == "wrongpath":
        dirs = dirs[i, perm]
    rows = []
    for j in (4, 6, 8):
        past = z["x"][s, j]
        gaze = forward(past[:, :, 3:5].reshape(-1, 2)).reshape(len(s), 10, 3)
        walk = ((x[:, :, :3] - past[:, :, :3]) / (110 if j == 4 else 55)).clip(-1, 1)
        if mode == "wrongview":
            gaze = gaze[i, perm]
        if mode == "wrongwalk":
            walk = walk[i, perm]
        if mode == "walk":
            gaze *= 0
        if mode == "view":
            walk *= 0
        if mode == "stale" and j != 4:
            gaze *= 0
        if mode == "now" and j != 8:
            gaze *= 0
        rows.append((gaze[:, :, None, None, :] * dirs).sum(4))
        if j != 8:
            rows.append((walk[:, :, None, None, :] * dirs).sum(4))
    return np.concatenate(rows, 3)


def orient(h, q, w, dist):
    rank = dist[q, 3, w].argmin(1)
    return np.c_[h[q, w, rank], h[q, w, 1 - rank]]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(ROUTE) as f, np.load(PATH) as path, np.load(BASE) as bank:
        out, design = build(z, d, b, f)
        for k in out:
            np.testing.assert_array_equal(out[k], bank[k])
        s = out["s"]
        q, w = out["q"], out["w"]
        np.testing.assert_array_equal(path["s"][b["ix"]], s)
        dirs = path["direction"][b["ix"]]
        x = design("full")
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in (
                "face",
                "walk",
                "view",
                "base",
                "wrongview",
                "wrongwalk",
                "line",
                "route",
                "stale",
                "now",
                "wrongpath",
            ):
                if split != "strict" and mode not in ("face", "walk", "view", "base", "wrongview", "line"):
                    continue
                h = heading(z, s, dirs, b["live"], mode)
                extra = orient(h, q, w, b["dist"])
                if mode == "base":
                    extra *= 0
                a = np.c_[x, extra].astype("f")
                out[split + "_" + mode] = fit(a, out["y"], tr[:, s[q]], te[:, s[q]], 313, True).sum(0)
                print(split, mode, flush=True)
            out[split + "_previous"] = bank[split + "_full"]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
