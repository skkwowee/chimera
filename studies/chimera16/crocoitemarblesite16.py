"""Heading near local exits as a predictor of the eventual plant site.
Fit destination on planted training rounds, forecast on every clock."""

import numpy as np
from crocoitecoralchoice16 import FILE as BASE
from crocoitecoralchoice16 import features, fit
from crocoitemarbleface16 import PATH, ROOT, ROUTE, development, g, heading, sample, torch

FILE = ROOT / "crocoitemarblesite-local.npz"


def tilt(z, s, f, dirs, mode):
    live = f["live"]
    h = heading(z, s, dirs, live, mode)
    # mean yaw projection over short, medium and long nav lookahead
    x = h.reshape(len(s), 10, 2, 5, 4)[:, :, :, :, :3].mean(4)
    gaze, walk = x[:, :, :, 4], x[:, :, :, 3]
    if mode == "stale":
        gaze = x[:, :, :, 0]
    if mode == "mid":
        gaze = x[:, :, :, 2]
    if mode == "oldwalk":
        walk = x[:, :, :, 1]
    near = np.exp(-f["dist"][:, 10:20, :, 0] / 900)
    carrier = f["held"][:, :, 0, None]
    fields = []
    for a in (gaze, walk):
        fields.append((a * carrier).sum(1))
        for j in (0, 5):
            u = a[:, j : j + 5] * live[:, j : j + 5, None]
            if (mode == "attack" and j == 5) or (mode == "defend" and j == 0):
                u *= 0
            fields.extend([u.sum(1), (u * near[:, j : j + 5]).sum(1)])
    v = np.stack(fields, 2)
    if mode == "base":
        v *= 0
    return v


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(PATH) as path, np.load(BASE) as a:
        s = f["s"]
        for bank in (a, path):
            np.testing.assert_array_equal(s, bank["s"])
        dirs = path["direction"]
        out = dict(s=s, site=a["site"])
        base = features(f, "full")
        for mode in (
            "face",
            "walk",
            "view",
            "line",
            "wrongpath",
            "wrongview",
            "wrongwalk",
            "stale",
            "mid",
            "oldwalk",
            "attack",
            "defend",
        ):
            v = tilt(z, s, f, dirs, mode)
            x = np.c_[base, v[:, 1] - v[:, 0]]
            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                out[split + "_base"] = a[split + "_full"]
                out[split + "_" + mode] = fit(x, a["site"], tr[:, s], te[:, s])
            print(mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
