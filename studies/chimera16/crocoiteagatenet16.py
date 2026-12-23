"""When does the original observer lose coverage, and is it replaced?
Predict at half a second after the opening death. Later samples at
one, two and three seconds can select outcome labels only."""

import numpy as np
from crocoiteagateray16 import FILE as ROLL
from crocoiteagateray16 import OWNER, RAY, ROOT, cosine, development, eye, sample
from crocoitecoralcue16 import contacts
from crocoiteonyxnet16 import fit, g, rotate, torch

FILE = ROOT / "crocoiteagatenet-local.npz"
NAMES = [
    "leave",
    "vacant",
    "relief",
    "backup",
    "lost_ray",
    "turn",
    "gone",
    "flash",
    "smoke",
    "two",
    "twoopen",
    "tworelief",
    "three",
    "persist",
    "recover",
    "late",
    "death",
    "reply",
    "win",
]


def labels(o, r, a):
    q, w = o["q"], o["w"]
    i = np.arange(len(w))
    self_ = w[:, None] == np.arange(10)
    ally = (w[:, None] // 5 == np.arange(10) // 5) & ~self_
    ready = r["line"][q, :, w] & ~r["blind"][q, :, w] & (r["angle"][q, :, w] >= np.cos(np.pi / 4))
    active, wall, line, view, flash = a["truth"][i, w].T
    leave = ~view
    sub = (a["truth"][:, :, 3] & ally).any(1)
    later = ~(ready & self_[:, None]).any(2)
    backup = (ready & ally[:, None]).any(2)
    np.testing.assert_array_equal(later[:, 1] & ~backup[:, 1], o["y"][:, 0])
    why = np.c_[active & ~wall, line & ~flash & leave, ~active, line & flash, wall & ~line]
    np.testing.assert_array_equal(why.sum(1), leave)
    return np.c_[
        leave,
        leave & ~sub,
        leave & sub,
        sub,
        why,
        later[:, 1],
        later[:, 1] & ~backup[:, 1],
        later[:, 1] & backup[:, 1],
        later[:, 2],
        leave & later[:, 1],
        leave & ~later[:, 1],
        ~leave & later[:, 1],
        o["y"][:, 7:10],
    ].astype("f")


def inputs(z, o, r, a):
    q, w = o["q"], o["w"]
    s = o["s"]
    live = r["live"]
    row = np.arange(len(w))
    ally = (w[:, None] // 5 == np.arange(10) // 5) & (w[:, None] != np.arange(10)) & live[q]
    enemy = (w[:, None] // 5 != np.arange(10) // 5) & live[q]
    x = z["x"][s, 8][q]
    point = o["lane"]
    gap = np.linalg.norm(eye(x) - point[:, None], axis=2)
    line = r["line"][:, 0][q, w]
    angle = r["angle"][:, 0][q, w]
    history = []
    for h in (4, 6, 7):
        prev = z["x"][s, h][q]
        aim = cosine(prev.reshape(-1, 15), np.repeat(point, 10, 0)).reshape(len(q), 10)
        prior = np.linalg.norm(eye(prev) - point[:, None], axis=2)
        history.extend([aim, prior - gap, np.linalg.norm(eye(prev) - eye(x), axis=2)])
    hist = np.stack(history, 2)
    state = np.stack(
        [
            line,
            r["wall"][:, 0][q, w],
            angle,
            np.exp(-gap / 700),
            x[:, :, 14] > 0,
            line * (angle >= np.cos(np.pi / 4)) * (x[:, :, 14] <= 0),
        ],
        2,
    )
    cues = contacts(z, r)
    pulse = np.concatenate(cues, 2)[q]
    orig = np.c_[w < 5, w == z["p"][s[q]], z["p"][s[q]] < 5, x[row, w, 5:8], x[row, w, 8].clip(0, 30), x[row, w, 9:12]]
    proj = a["projection"]
    shift = rotate(live)[q]

    def make(mode):
        k = {"reverse": 1, "wide": 2, "slow": 3}.get(mode, 0)
        ray, dot, turn = proj[:, :, k].transpose(3, 0, 1, 2)
        if mode == "wrong":
            ray, dot, turn = [h[row[:, None], shift] for h in (ray, dot, turn)]
        if mode == "static":
            ray = np.broadcast_to(line[:, :, None], ray.shape)
        if mode == "fixed":
            turn = dot
        extra = np.concatenate([ray, dot, turn, ray * (turn >= np.cos(np.pi / 4))], 2)
        if mode == "base":
            extra *= 0
        sound = pulse.copy()
        if mode == "mute":
            sound *= 0
        if mode == "silent":
            sound[:, :, [1, 2, 7, 8, 13, 14]] = 0
        if mode == "donor":
            sound = sound[row[:, None], shift]
        if mode == "earlier":
            sound[:, :, 12:] = sound[:, :, 6:12]
        vec = np.concatenate([state, hist, extra], 2)
        own = vec[row, w]

        def others(mask):
            v = vec * mask[:, :, None]
            return np.c_[v.max(1), v[:, :, 5].sum(1)]

        team = others(ally)
        if mode == "solo":
            team *= 0
        return np.c_[orig, own, team, others(enemy), sound[row, w]].astype("f")

    return make


def load(z):
    with np.load(OWNER) as o, np.load(RAY) as r, np.load(ROLL) as a:
        out = {k: o[k] for k in ("q", "w", "s", "backup", "enemy")}
        for k in ("q", "w", "s"):
            np.testing.assert_array_equal(a[k], o[k])
        out["y"] = labels(o, r, a)
        make = inputs(z, o, r, a)
    return out, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, make = load(z)
    s = out["s"][out["q"]]
    print(out["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in (
            "full",
            "base",
            "wrong",
            "reverse",
            "static",
            "fixed",
            "mute",
            "silent",
            "solo",
            "donor",
            "wide",
            "slow",
            "earlier",
        ):
            if split != "strict" and mode not in ("full", "base", "reverse", "mute", "solo", "static", "fixed"):
                continue
            mat = make(mode)
            assert np.isfinite(mat).all()
            out[split + "_" + mode] = fit(mat, out["y"], tr[:, s], te[:, s], 509, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
