"""Predict turns and return kills with matched firing alternatives."""

import numpy as np
from crocoitehambergitelocal16 import development, fit, g, make_inputs, torch
from crocoitekornerupineevents16 import FILE as EVENTS
from crocoitekornerupineevents16 import LOCAL, ROOT, sample

FILE = ROOT / "crocoitekornerupinenet-local.npz"


def builder(z, a, e):
    n = len(a["q"])
    base = make_inputs(z, a)("self")
    row, src, kind, j, time, dist, ang, alt, other, fake, match, strict, view, end = e.T
    row = row.astype(int)
    near = dist <= np.where(kind == 0, 1800, 1100)

    def design(mode):
        use = near.copy()
        if mode == "mute":
            use[:] = False
        if mode == "shot":
            use &= kind == 0
        if mode == "step":
            use &= kind == 1
        if mode in ("matched", "placebo", "swapshot", "swapstep"):
            use &= strict > 0
        if mode == "no_killer":
            use &= src != a["killer"][row]
        if mode == "blind":
            use &= view == 0
        if mode == "wide":
            use[:] = True
        shift = (mode == "placebo") | ((mode == "swapshot") & (kind == 0)) | ((mode == "swapstep") & (kind == 1))
        theta = np.where(shift, fake, ang)
        if mode == "window":
            theta = end
        weight = use.astype(float) * np.exp(-dist / 1300)
        key = (row * 6 + 2 * j + kind).astype(int)

        def total(v):
            return np.bincount(key, weights=v, minlength=n * 6)

        peak = np.zeros(n * 6)
        np.maximum.at(peak, key, weight)
        side = total(weight * np.sin(theta))
        if mode == "unsigned":
            side *= 0
        fixed = np.c_[total(use), peak, total(weight * np.cos(theta))]
        x = base.copy()
        x[:, 0, -24:] = np.c_[fixed, side].reshape(n, 24)
        x[:, 1, -24:] = np.c_[fixed, -side].reshape(n, 24)
        return x.reshape(2 * n, -1)

    return design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as f, np.load(EVENTS) as b:
        a = {k: f[k] for k in ("s", "q", "u", "killer", "dead", "y", "own", "told")}
        for k in ("s", "q", "u"):
            np.testing.assert_array_equal(a[k], b[k])
        a["available"] = b["available"]
        make = builder(z, a, b["events"])
    i = np.repeat(a["s"][a["q"]], 2)
    y = a["y"]
    modes = (
        "mute",
        "exact",
        "window",
        "unsigned",
        "matched",
        "placebo",
        "swapshot",
        "swapstep",
        "shot",
        "step",
        "blind",
        "wide",
        "no_killer",
    )
    inputs = {m: make(m) for m in modes}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in inputs.items():
            a[split + "_" + mode] = fit(x, y.reshape(len(i), -1), tr[:, i], te[:, i], 769, True).sum(0).reshape(y.shape)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
