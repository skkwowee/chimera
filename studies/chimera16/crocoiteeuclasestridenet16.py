"""Approach, braking and turning over consecutive eighth seconds.
Use only the channels vacated by explicit demo events."""

import numpy as np
from crocoiteeuclasecuesource16 import (
    GRID,
    KIT,
    ROOT,
    SEEDS,
    STATE,
    design,
    development,
    extra,
    g,
    grid,
    history,
    rotate,
    sample,
    torch,
    train,
    variants,
)

FILE = ROOT / "crocoiteeuclasestridenet-local.npz"
MODES = ("full", "speed", "brake", "bearing", "stale", "wrong", "actor", "rival", "direct")


def kinematics(z, b):
    _, q, j, path = grid(z)
    t, u, v = b["t"], b["u"], b["v"]
    np.testing.assert_array_equal(b["q"], q[t])
    np.testing.assert_array_equal(b["j"], j[t])
    alt = rotate(path[:, -1, :, 5] > 0)
    r = t[:, None]

    def mag(x):
        return np.linalg.norm(x, axis=-1)

    def dot(a, b):
        return (a * b).sum(-1)

    def measure(mode):
        k = 2 if mode == "stale" else 4
        a, b, c = path[:, k - 2], path[:, k - 1], path[:, k]
        vel = (c[:, :, :2] - b[:, :, :2]) / 32
        old = (b[:, :, :2] - a[:, :, :2]) / 32
        speed, pre = mag(vel), mag(old)
        slow = pre - speed
        stop = (pre > 0.4) & (speed < 0.25)
        reverse = np.maximum(-dot(vel, old), 0)
        shift = mag(vel - old)
        height = (c[:, :, 2] - b[:, :, 2]) / 24
        out = []
        for i, l in ((u[:, None], v), (v, u[:, None])):
            src = alt[r, i] if mode == "wrong" else i
            src = np.broadcast_to(src, v.shape)
            p = r, src
            gap = c[r, l, :2] - c[r, i, :2]
            unit = gap / mag(gap).clip(1)[:, :, None]
            forward = dot(vel[p], unit)
            side = vel[p][:, :, 0] * unit[:, :, 1] - vel[p][:, :, 1] * unit[:, :, 0]
            wide = abs(side)
            gain = dot((vel - old)[p], unit)
            body = np.stack(
                [speed[p], pre[p], height[p], slow[p], stop[p], shift[p], reverse[p], forward, wide, gain, side], 2
            )
            out.append(2 * body.clip(-1.5, 1.5).astype("f"))
        return out

    return {mode: measure(mode) for mode in ("full", "stale", "wrong")}


def decorate(x, ok, features, mode):
    data = x.copy()
    for h, (start, off) in enumerate(((0, 86), (41, 100))):
        src = features.get(mode, features["full"])[h].copy()
        if mode == "speed":
            src[:, :, 3:] = 0
        if mode == "brake":
            src[:, :, :3] = 0
            src[:, :, 7:] = 0
        if mode == "bearing":
            src[:, :, :7] = 0
        if mode == ("rival" if h == 0 else "actor"):
            src *= 0
        cols = np.r_[start + np.array([11, 12]), off + 5 : off + 14]
        assert not data[:, :, cols].any()
        data[:, :, cols] = src
    data[~ok] = 0
    assert np.isfinite(data).all()
    return data


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as b, np.load(KIT) as kit, np.load(STATE) as a:
        t, u, ok = b["t"], b["u"], b["live"]
        ix = np.unique(t, return_index=True)[1]
        q, j = b["q"][ix], b["j"][ix]
        i = b["s"][q]
        np.testing.assert_array_equal(b["s"], a["s"])
        hp = (a["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")
        x = design(b, kit, "combined")
        h = history(z, b)
        base = variants(z, b, h, x)("clean")
        features = kinematics(z, b)
        full = np.zeros((len(i), 10, 5, x.shape[2] + h.shape[2]), "f")
        mask = np.zeros(full.shape[:3], bool)
        mask[t, u] = ok
        y = np.zeros((len(i), 10, 20), "f")
        y[t, u, :10] = b["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        y[t, u, 10:] = extra(b, z)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            full[t, u] = decorate(base, ok, features, mode)
            lab = y.copy()
            if mode == "direct":
                lab[:, :, 3:] = 0
            for seed in SEEDS:
                out[split + "_" + mode + str(seed)] = train(
                    full, lab, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed
                )[t, u]
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
