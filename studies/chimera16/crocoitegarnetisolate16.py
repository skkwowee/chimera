"""Which living players have mutual aim or teammates covering
the same threat? Spectator diagnostics on intact rosters only."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitegarnetjoint16 import ROOT, I, J, data, degrees, development, g, sample, torch, train

FILE = ROOT / "crocoitegarnetisolate-squad-local.npz"


def cues(z, s, live, j):
    x = z["x"][s, j]
    view = z["view"][s, j - 1]
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    ally = same & ~np.eye(10, dtype=bool)
    visible = view & ~same & live[:, :, None] & live[:, None, :] & (x[:, :, 14, None] <= 0)
    aim = np.exp(-degrees(x) / 12) * visible
    inc = aim.transpose(0, 2, 1)
    mutual = np.minimum(aim, inc)
    # i is threatened by j, k is i's ally watching j.
    cover = (aim[:, None, :, :] * ally[None, :, :, None]).max(2)
    watched = inc * cover
    # j has a teammate who could cover against i.
    cross = aim * cover.transpose(0, 2, 1)
    far = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-far / 650)
    friend = near * ally * live[:, None, :]
    hp = x[:, :, 5].clip(0, 100) / 100
    unary = np.stack(
        [
            m
            for v in (
                aim,
                mutual,
                watched,
                cross,
                inc * (1 - cover),
                friend,
                aim * hp[:, None, :],
                inc * hp[:, None, :],
                near * aim,
                near * inc,
            )
            for m in (v.sum(2), v.max(2))
        ],
        2,
    )

    def either(m):
        return np.maximum(m[:, I, J], m[:, J, I])

    shared = (aim[:, I] * aim[:, J]).max(2)
    source = (inc[:, I] * inc[:, J]).max(2)
    edge = np.stack([either(mutual), either(watched), shared, source, either(inc * (1 - cover)), either(near * inc)], 2)
    return unary, edge


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, x, edges, y, live = data(z, d)
    s = a["s"]
    now, pair = cues(z, s, live, 8)
    old, prior = cues(z, s, live, 4)
    perm = rotate(live)
    wrong = now[np.arange(len(s))[:, None], perm]
    lookup = np.zeros((10, 10), int)
    lookup[I, J] = lookup[J, I] = np.arange(45)
    bad = pair[np.arange(len(s))[:, None], lookup[perm[:, I], perm[:, J]]]
    bank = dict(s=s)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "full", "early", "peer", "team", "close"):
            u = now.copy()
            h = pair.copy()
            # Unary columns 4:10 carry third player coverage, plus friendly range 10:12.
            # Edge columns 1:5 include third player cover and common targets.
            if mode in ("base", "close"):
                u[:, :, 4:10] = 0
                h[:, :, 1:5] = 0
                if mode == "base":
                    u[:, :, 10:12] = 0
            if mode in ("early", "peer"):
                u[:, :, 4:10] = (old if mode == "early" else wrong)[:, :, 4:10]
                h[:, :, 1:5] = (prior if mode == "early" else bad)[:, :, 1:5]
            if mode == "team":
                u[:, :, :4] = 0
                u[:, :, 12:] = 0
                h[:, :, [0, 5]] = 0
            active = True
            feats = np.concatenate([x, u], 2).astype("f")
            edge = edges.copy()
            edge = np.concatenate([edge, h * active], 2).astype("f")
            bank[split + "_" + mode] = train(feats, edge, y, live, tr[:, s], te[:, s], mode)
            print(split, mode, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
