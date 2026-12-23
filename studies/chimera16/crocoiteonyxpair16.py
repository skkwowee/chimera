"""Name the teammate covering a fixed point after the owner leaves it.
For each live teammate, forecast joint events directly and compare with
independent combinations. Future coverage appears only in labels."""

import numpy as np
from crocoitecoralcue16 import contacts
from crocoiteonyxnet16 import FILE as OWNER
from crocoiteonyxnet16 import GRID, RAY, ROOT, cosine, development, eye, fit, g, sample, torch

FILE = ROOT / "crocoiteonyxpair-local.npz"
NAMES = ["two", "five", "take2", "take5", "move", "death", "both", "handoff"]


def pairs(z, a, b, r):
    q, w = a["q"], a["w"]
    s = a["s"]
    live = b["live"]
    i, u = np.where(live[q] & (w[:, None] // 5 == np.arange(10) // 5) & (w[:, None] != np.arange(10)))
    t = q[i]
    v = w[i]
    ally = r["line"][t, :, v, u] & ~r["blind"][t, :, v, u] & (r["angle"][t, :, v, u] >= np.cos(np.pi / 4))
    owner = r["line"][t, :, v, v] & ~r["blind"][t, :, v, v] & (r["angle"][t, :, v, v] >= np.cos(np.pi / 4))
    assert owner[:, 0].all()
    moving = b["move"][t, 2, v]
    y = np.c_[
        ally[:, 1],
        ally[:, 3],
        ally[:, 1] & ~owner[:, 1],
        ally[:, 3] & ~owner[:, 3],
        moving,
        ~b["survive"][t, 2, u],
        moving & ally[:, 3],
        ~owner[:, 3] & ally[:, 3] & ~ally[:, 0],
    ]
    np.testing.assert_array_equal(np.bincount(i, weights=y[:, 3]) > 0, a["y"][:, 4])
    out = dict(i=i, u=u, s=s, q=q, w=w, y=y.astype("f"), ready=ally[:, 0], backup=a["backup"])
    point = a["lane"][i]
    cues = contacts(z, b)
    line = r["line"][:, 0]
    wall = r["wall"][:, 0]
    dist = b["dist"]
    x = z["x"][s, 8]

    def person(slot, mode):
        now = x[t, slot]
        gap = np.linalg.norm(eye(now) - point, axis=1)
        angle = cosine(now, point)
        route = dist[t, 3, slot]
        old = z["x"][s[t], 4, slot]
        mid = z["x"][s[t], 6, slot]
        base = np.c_[
            now[:, 5:8],
            now[:, 9:12],
            now[:, 14] > 0,
            route.min(1),
            route.max(1),
            gap,
            np.exp(-gap / 600),
            angle,
            line[t, v, slot],
            wall[t, v, slot],
            line[t, v, slot] * (angle >= np.cos(np.pi / 4)),
        ]
        seq = []
        for pose in (old, mid):
            oldgap = np.linalg.norm(eye(pose) - point, axis=1)
            seq.extend([cosine(pose, point), oldgap - gap, np.linalg.norm(eye(pose) - eye(now), axis=1)])
        pulse = np.column_stack([c[t, slot] for c in cues])
        return np.c_[base, np.column_stack(seq) * (mode != "still"), pulse * (mode != "mute")]

    ix = np.arange(len(i))
    next_ = np.where(
        (ix + 1 < len(i)) & (i[np.minimum(ix + 1, len(i) - 1)] == i),
        ix + 1,
        np.repeat(np.flatnonzero(np.r_[True, np.diff(i) != 0]), np.bincount(i)),
    )
    assert np.all(i[next_] == i)

    def design(mode):
        j = u[next_] if mode == "wrong" else u
        gap = np.linalg.norm(eye(x[t, j]) - eye(x[t, v]), axis=1)
        direct = person(j, mode)
        anchor = person(v, mode)
        return np.c_[direct, anchor * (mode != "solo"), gap, v < 5, j == z["p"][s[t]], v == z["p"][s[t]]].astype("f")

    return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(OWNER) as a, np.load(GRID) as b, np.load(RAY) as r:
        for v in (b, r):
            np.testing.assert_array_equal(a["s"], v["s"])
        out, design = pairs(z, a, b, r)
        s = out["s"][out["q"][out["i"]]]
        print(len(s), out["y"].sum(0), flush=True)
        features = {mode: design(mode) for mode in ("full", "still", "wrong", "mute", "solo")}
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode, x in features.items():
                out[split + "_" + mode] = fit(x, out["y"], tr[:, s], te[:, s], 421, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
