"""Use five vacant per-player channels to test live weapon timing.
Relative clocks are proxies, never actual subsequent shot times."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclasefirecontext16 import experiment
from crocoiteeuclasefirenet16 import ROOT, transform
from crocoiteeuclaseonsetkit16 import FILE as KIT
from riebeckitevalue16 import classes

FILE = ROOT / "crocoiteeuclaseonsetgun-local.npz"
MODES = ("type", "timer", "spray", "combined", "past", "wrong", "own", "enemy")


def state(b, moment):
    x = b["x"][:, moment]
    names = b["guns"][:, moment].copy()
    names[np.isin(names, ["p90", "pp-bizon", "m249", "negev", "sawed-off"])] = "mp9"
    role = classes(names)
    gun = (role >= 4) & (role <= 7)
    loaded = gun & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    wait = np.maximum(
        np.nan_to_num(x[:, :, 3] / 2 - x[:, :, 0] * 64), np.nan_to_num((x[:, :, 4] - x[:, :, 0]) * 64)
    ).clip(0, 128)
    delay = loaded * np.exp(-wait / 10)
    recoil = np.nan_to_num(x[:, :, 5]).clip(0, 10) / 10
    penalty = np.nan_to_num(x[:, :, 2]).clip(0, 0.5) * 2
    shots = np.nan_to_num(x[:, :, 1]).clip(0, 10) / 10
    age = np.nan_to_num(x[:, :, 0] - x[:, :, 6], nan=10).clip(0, 10)
    speed = np.nan_to_num(x[:, :, 7], nan=1).clip(0, 1)
    return x, role, loaded, wait, delay, recoil, penalty, shots, age, speed


def design(a, b, mode):
    x = transform(a, "noshot")
    raw, role, loaded, wait, delay, recoil, penalty, shots, age, speed = state(b, 0 if mode == "past" else 1)
    t, u, v = a["t"], a["u"], a["v"]
    np.testing.assert_array_equal(b["q"][t], a["q"])
    np.testing.assert_array_equal(b["j"][t], a["j"])
    if mode == "type":
        cols = [role == k for k in (4, 5, 6, 7, 2)]
    elif mode == "timer":
        cols = [loaded, delay, wait > 8, wait > 24, np.exp(-age * 5)]
    elif mode == "spray":
        cols = [recoil, penalty, shots, 1 - speed, np.exp(-age * 5)]
    else:
        cols = [role == 4, role == 5, delay, recoil, 1 - speed]
    extra = np.stack(cols, 2).astype("f")
    if mode == "wrong":
        perm = rotate(raw[:, :, 10] > 0)
        extra = np.take_along_axis(extra, perm[:, :, None], axis=1)
    index = np.array([8, 9, 10, 13, 16])
    for off, who in ((0, u[:, None]), (41, v)):
        assert not x[:, :, off + index].any()
        if (mode == "own" and off) or (mode == "enemy" and not off):
            continue
        x[:, :, off + index] = 3 * extra[t[:, None], who]
    x[~a["live"]] = 0
    assert np.isfinite(x).all()
    return x


if __name__ == "__main__":
    experiment(KIT, MODES, design, FILE)
