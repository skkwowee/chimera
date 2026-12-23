"""Paired angular readiness at +32. Every input is fixed at +32 or earlier.
A frozen crosshair can meet a moving target without any mouse input."""

import numpy as np
from crocoitepreaimaudit16 import FILE as AUDIT
from crocoitetakeaim16 import ROOT, at, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitepreaimphys-projected-local.npz"


def norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True).clip(0.0001)


def scale(delta):
    a = delta.copy()
    a[:, 2] = 0
    return a * np.minimum(1.0, 32 / norm(a))


def forward(angles):
    yaw, pitch = np.deg2rad(angles).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def miss(a, b, shift, turn):
    gap = b[:, :3] - a[:, :3] + shift
    gap[:, 2] += 18 * (a[:, 11] - b[:, 11])
    aim = forward(a[:, 3:5] + turn)
    head = gap.copy()
    gap[:, 2] -= 19 - 4 * b[:, 11]

    def angle(vec):
        return np.rad2deg(np.arccos(((vec * aim).sum(1) / norm(vec)[:, 0]).clip(-1, 1)))

    h, c = angle(head), angle(gap)
    radius = np.rad2deg(np.arctan(5 / norm(head)[:, 0]))
    return np.c_[np.log1p(h), np.exp(-h / 4), np.exp(-h / radius), np.exp(-c / 6)]


def motion(z, s, w, p, move):
    a = at(z, 32)[s, w]
    b = at(z, 32)[s, p]
    da = scale(a[:, :3] - at(z, 24)[s, w, :3])
    db = scale(b[:, :3] - at(z, 24)[s, p, :3])

    def change(x, i):
        delta = (x[:, 3:5] - at(z, 24)[s, i, 3:5] + 180) % 360 - 180
        return delta * np.minimum(1.0, 10 / norm(delta))

    ta, tb = change(a, w), change(b, p)
    projected = move[:, 0, :, :3]
    available = projected.any(2)
    step = np.where(available.any(1), np.array([1, 2, 4])[available.argmax(1)], 2)[:, None]
    now = np.c_[miss(a, b, 0, 0), miss(b, a, 0, 0)]

    def features(mode):
        shift = {"freeze": db, "still": -da, "reverse": da - db}.get(mode, db - da)
        factor = {"turn": 1.0, "counter": -1.0}.get(mode, 0.0)
        t = step if mode != "late" else 4
        pa = miss(a, b, shift * t, ta * factor * t)
        pb = miss(b, a, -shift * t, tb * factor * t)
        return np.c_[pa, pb, pa[:, 1] - pb[:, 1], np.minimum(pa[:, 1], pb[:, 1])]

    return now, features, available, step


def prepare(z):
    a, make = build(z)
    with np.load(AUDIT) as f:
        for key in ("s", "p", "w", "v", "q", "time"):
            np.testing.assert_array_equal(f[key], a[key])
        a.update(y=f["y"], give=f["give"], take=f["take"])
        move = f["move"]
    s, w, p = a["s"], a["w"], a["p"]
    now, proj, available, step = motion(z, s, w, p, move)
    core = make("edge")
    a.update(project=available.any(1), step=step[:, 0], now=now, aim=proj("full"))

    def design(mode):
        return np.c_[core, now * (mode != "base"), proj(mode) * (mode not in ("base", "current"))].astype("f")

    return a, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    s = a["s"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "current", "reverse", "freeze", "still", "late", "turn", "counter", "direct"):
            if split != "strict" and mode in ("freeze", "still", "late", "counter", "direct"):
                continue
            x = design(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (332, 333)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
