"""Expose opening killer geometry to every model. Does shot bearing
still add directional information conditional on who got first blood?"""

import numpy as np
from crocoiteeuclaseshot16 import ROOT, audio, data, development, fit, g, sample, torch

FILE = ROOT / "crocoiteeuclasecontrol-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    src = audio(z, a)
    base = make("mute")
    i = a["s"][a["q"]]
    u = a["u"]
    killer = z["p"][i]
    target = z["x"][i, 8, killer]
    eye = z["x"][i, 8, u]
    vec = target[:, :3] - eye[:, :3]
    angle = np.arctan2(vec[:, 1], vec[:, 0]) - np.deg2rad(eye[:, 3])
    other = u != killer
    side = np.sin(angle) * other
    same = u // 5 == killer // 5
    weight = np.exp(-np.linalg.norm(vec, axis=1) / 1300) * other
    fixed = np.c_[same, weight, np.cos(angle) * other]
    signed = np.c_[side, side * weight, side * same, side * weight * same]
    extra = np.stack([np.c_[fixed, signed], np.c_[fixed, -signed]], 1)
    s = np.repeat(i, 2)
    y = a["y"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("shot", "mute", "unsigned", "exclude", "wrong"):
            x = np.concatenate([src(base, mode), extra], axis=2).reshape(len(s), -1).astype("f")
            a[split + "_" + mode] = fit(x, y.reshape(len(s), -1), tr[:, s], te[:, s], 709, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
