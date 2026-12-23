"""At +32, predict which forward lanes retain an ally as the owner moves.
Only index zero of the ray bank may enter an explanatory variable."""

import numpy as np
from crocoitemarbleface16 import PATH, ROUTE, build, fit, g, heading, orient, rotate, torch
from crocoiteonyxray16 import FILE as RAY
from crocoiteonyxray16 import GRID, ROOT, cosine, development, eye, sample

FILE = ROOT / "crocoiteonyxnet-local.npz"
NAMES = ["open2", "open3", "open5", "leave", "relief", "danger", "shift", "death", "reply", "win"]


def labels(a, b):
    q, w = b["q"], b["w"]
    friend = w[:, None] // 5 == np.arange(10) // 5
    own = w[:, None] == np.arange(10)
    line = a["line"][q, :, w]
    ready = line & (a["angle"][q, :, w] >= np.cos(np.pi / 4)) & ~a["blind"][q, :, w]
    self_ = (ready & own[:, None]).any(2)
    ally = (ready & (friend & ~own)[:, None]).any(2)
    enemy = (ready & ~friend[:, None]).any(2)
    open_ = ~(self_ | ally)
    y = np.c_[open_[:, 1:], ~self_[:, 3], ~self_[:, 3] & ally[:, 3], open_[:, 3] & enemy[:, 3], b["y"][:, [2, 4, 7, 8]]]
    return y.astype("f"), self_[:, 0], ally[:, 0], enemy[:, 0]


def fields(z, b, a):
    s = a["s"]
    q, w = b["q"], b["w"]
    live = a["live"]
    other = w[:, None] != np.arange(10)
    friend = w[:, None] // 5 == np.arange(10) // 5
    ally = friend & other & live[q]
    opp = ~friend & live[q]
    pos = a["lane"][q, w]
    x = z["x"][s, 8]
    point = x[q]
    clear = a["line"][:, 0][q, w]
    visible = a["wall"][:, 0][q, w]
    blind = point[:, :, 14] > 0
    dot = a["angle"][:, 0][q, w]
    gap = np.linalg.norm(eye(point) - pos[:, None], axis=2)
    close = np.exp(-gap / 700)
    row = np.arange(len(q))
    shift = rotate(live)[q]

    def history(j):
        past = z["x"][s, j][q]
        gaze = cosine(past.reshape(-1, 15), np.repeat(pos, 10, 0)).reshape(len(q), 10)
        progress = np.linalg.norm(eye(past) - pos[:, None], axis=2) - gap
        return gaze, progress.clip(-100, 100) / 100

    old, run = history(4)
    mid, step = history(6)

    def design(mode):
        view = visible if mode == "smoke" else clear
        aim = dot[row[:, None], shift] if mode == "wrong" else dot
        if mode == "stale":
            aim = old
        moving = run * 0 if mode == "static" else run
        change = step * 0 if mode == "static" else step
        ready = view * (aim >= np.cos(np.pi / 4)) * (~blind)
        vectors = np.stack(
            [
                close,
                visible,
                view,
                aim,
                view * aim,
                ready,
                ready * close,
                old,
                mid,
                moving,
                change,
                view * change,
                view * (aim - mid),
            ],
            2,
        )

        def pool(mask):
            v = vectors * mask[:, :, None]
            return np.c_[v.max(1), v.sum(1)]

        own = vectors[row, w]
        team = pool(ally)
        enemy = pool(opp)
        if mode == "solo":
            team *= 0
        if mode == "hidden":
            enemy *= 0
        return np.c_[own, team, enemy] * (mode != "base")

    return design


def data(z, d):
    with np.load(GRID) as grid, np.load(ROUTE) as f, np.load(PATH) as path, np.load(RAY) as a:
        b, make = build(z, d, grid, f)
        s = b["s"]
        for arr in (path["s"][grid["ix"]], a["s"]):
            np.testing.assert_array_equal(s, arr)
        dirs = path["direction"][grid["ix"]]
        h = heading(z, s, dirs, grid["live"], "face")
        extra = orient(h, b["q"], b["w"], grid["dist"])
        y, seen, backup, enemy = labels(a, b)
        q, w = b["q"], b["w"]
        keep = seen & a["valid"][q, w]
        base = {k: np.c_[make(k), extra][keep] for k in ("full", "none", "solo")}
        out = dict(
            q=q[keep],
            w=w[keep],
            s=s,
            y=y[keep],
            backup=backup[keep],
            enemy=enemy[keep],
            lane=a["lane"][q[keep], w[keep]],
        )
        more = fields(z, b, a)

        def design(mode):
            k = {"nocue": "none", "local": "solo"}.get(mode, "full")
            return np.c_[base[k], more(mode)[keep]].astype("f")

        return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, design = data(z, d)
    s = out["s"][out["q"]]
    print(len(s), out["backup"].sum(), out["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "solo", "wrong", "nocue", "static", "stale", "hidden", "smoke", "local"):
            if split != "strict" and mode not in ("full", "base", "solo", "wrong", "nocue"):
                continue
            x = design(mode)
            assert np.isfinite(x).all()
            out[split + "_" + mode] = fit(x, out["y"], tr[:, s], te[:, s], 389, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
