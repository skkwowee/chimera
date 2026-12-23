"""Forecast reacquisition from a sweep of possible exit directions.
Ablate evidence, motion, shooter identity and direct combat transfer."""

import numpy as np
from crocoiteagatenet16 import fit, g, torch
from crocoiteaxinitepredict16 import FILE as PATH
from crocoiteaxinitepredict16 import POINTS, RAW, ROOT, development, sample
from crocoitefeedten16 import events

FILE = ROOT / "crocoiteaxinitereturn-local.npz"
NAMES = ["sight", "gone", "hit", "hurt", "kill", "death", "first"]


def cues(z, a):
    count = events(z)
    q = a["q"]
    i = a["s"][q]
    t = 32 + 8 * a["j"]
    from crocoiteaxinitecast16 import FILE as CAST

    with np.load(CAST) as b:
        t += 8 * b["j"][a["h"]]
    key = 100 * z["r"][i].astype(np.int64) * 10**7 + z["t"][i] + t
    v = a["v"]
    u = a["u"]
    from crocoitecostnet16 import rotate

    with np.load(RAW) as b:
        live = b["x"][q, (t - 32) // 8, :, 5] > 0
    wrong = rotate(live)[np.arange(len(v)), v]

    def make(mode):
        cols = []
        for p in (u, wrong if mode == "wrong" else v):
            clock = key + p * 10**7
            for k in ("step", "shot", "take"):
                col = count(k, -8, 0, clock) > 0
                if mode == "mute" or (mode == "sound" and k == "take"):
                    col *= False
                cols.append(col)
        return np.column_stack(cols)

    return make


def design(a):
    velocity = np.linalg.norm(a["speed"], axis=1)
    distance = np.linalg.norm(POINTS[None] - np.c_[velocity * 0.35, velocity * 0][:, None], axis=2)
    prior = np.exp(-distance / 90)

    def make(mode):
        seen = a["fixed" if mode == "static" else "moving"]
        p = prior.copy()
        count = a["count"]
        if mode == "random":
            count = np.take_along_axis(count, np.random.default_rng(811).random(count.shape).argsort(1), 1)
        if mode == "prior":
            count = count * 0
        w = p * 0.1**count
        w /= w.sum(1, keepdims=True)
        p /= p.sum(1, keepdims=True)
        v = seen[:, :25]
        forecast = np.c_[
            v.mean(1),
            seen[:, 12],
            seen[:, 25],
            (v * p).sum(1),
            (v * w).sum(1),
            a["last"].mean(1),
            count.mean(1),
            count.max(1),
        ]
        if mode == "prior":
            forecast[:, 5:] = 0
        if mode == "base":
            forecast *= 0
        return np.c_[a["state"], velocity, forecast]

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(PATH) as a:
        make = design(a)
        extra = cues(z, a)
        i = a["s"][a["q"]]
        out = {k: a[k] for k in ("s", "q", "h", "j", "y", "double")}
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "prior", "random", "static", "base", "mute", "sound", "wrong", "direct"):
                x = np.c_[make(mode), extra(mode)].astype("f")
                y = a["y"].copy()
                if mode == "direct":
                    y[:, :2] = 0
                out[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 811, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
