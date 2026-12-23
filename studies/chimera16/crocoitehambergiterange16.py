"""Separate realistic uncertainty in cue location from privileged
geometry. Distance cuts are sensitivity tests, never hearing rules."""

import numpy as np
from crocoitehambergitelocal16 import FILE as LOCAL
from crocoitehambergitelocal16 import (
    ROOT,
    development,
    events,
    fit,
    g,
    make_inputs,
    rotate,
    sample,
    torch,
)

FILE = ROOT / "crocoitehambergiterange-local.npz"


def features(z, a):
    s = a["s"]
    q, u = a["q"], a["u"]
    i = s[q]
    eye = z["x"][i, 8, u]
    base = make_inputs(z, a)("self")
    assert not base[:, :, -24:].any()
    live = z["x"][s, 8, :, 5] > 0
    other = rotate(live)[q]
    enemy = live[q] & (np.arange(10) // 5 != u[:, None] // 5)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)

    def make(mode):
        blocks = []
        for j in (4, 6, 8):
            t = z["off"][j]
            target = z["x"][i, j]
            vec = target[:, :, :3] - eye[:, None, :3]
            dist = np.linalg.norm(vec, axis=2)
            event_dist = np.linalg.norm(target[:, :, :3] - target[np.arange(len(i)), u, None, :3], axis=2)
            angle = np.arctan2(vec[:, :, 1], vec[:, :, 0]) - np.deg2rad(eye[:, 3, None])
            if mode == "wrong":
                angle = np.take_along_axis(angle, other, 1)
            if mode == "coarse":
                angle = np.round(angle * 4 / np.pi) * np.pi / 4
            for key, radius in (("shot", 1800), ("step", 800)):
                end = t - 16 if mode == "stale" else t
                use = enemy & (count(key, end - 16, end, clock)[q] > 0)
                if mode == "far":
                    use &= event_dist > radius
                elif mode not in ("wide", "wide_step"):
                    use &= event_dist <= radius
                if mode in ("shot", "step", "wide_step") and mode.split("_")[-1] != key:
                    use[:] = False
                if mode == "mute":
                    use[:] = False
                w = use * np.exp(-dist / 1300)
                if mode == "coarse":
                    w = use.astype(float)
                f = np.c_[use.sum(1), w.max(1), (w * np.cos(angle)).sum(1)]
                h = (w * np.sin(angle)).sum(1)
                if mode == "unsigned":
                    h *= 0
                blocks.append(np.stack([np.c_[f, h], np.c_[f, -h]], 1))
        x = base.copy()
        x[:, :, -24:] = np.concatenate(blocks, 2)
        return x

    np.testing.assert_allclose(make("wide"), make_inputs(z, a)("sound"), atol=1e-5)
    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as f:
        a = {k: f[k] for k in ("s", "q", "u", "killer", "dead", "y", "own", "told")}
    make = features(z, a)
    i = np.repeat(a["s"][a["q"]], 2)
    y = a["y"]
    inputs = {
        m: make(m).reshape(len(i), -1)
        for m in ("mute", "wide", "near", "coarse", "shot", "step", "wide_step", "wrong", "unsigned", "stale", "far")
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in inputs.items():
            a[split + "_" + mode] = fit(x, y.reshape(len(i), -1), tr[:, i], te[:, i], 743, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
