"""Does local contact explain destination beyond ten-player approach?
Demo event ranges are smooth proximity proxies only."""

import numpy as np
from crocoitecoralchoice16 import FILE as CHOICE
from crocoitecoralchoice16 import ROOT, ROUTE, development, features, fit, g, rotate, sample, torch
from crocoitefeedten16 import degrees, events

FILE = ROOT / "crocoitecoralcue-local.npz"


def contacts(z, f):
    s = f["s"]
    live = f["live"]
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    enemy = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & live[:, None, :]

    def window(h, j):
        x = z["x"][s, j]
        gap = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)

        def heard(k, r):
            return (np.exp(-gap / r) * enemy * (count(k, h - 16, h, clock) > 0)[:, None, :]).max(2)

        seen = z["view"][s, j - 1] & enemy & (degrees(x) <= 45) & (x[:, :, 14, None] <= 0)
        return np.stack(
            [
                seen.any(2),
                heard("step", 500),
                heard("shot", 1300),
                count("take", h - 16, h, clock) > 0,
                count("shot", h - 16, h, clock) > 0,
                x[:, :, 14] > 0,
            ],
            2,
        )

    return window(0, 4), window(16, 6), window(32, 8)


def encode(f, cues, mode):
    live = f["live"]
    target = np.exp(-f["dist"][:, 10:20, :, 0] / 850)
    speed = ((f["dist"][:, :10, :, 0] - f["dist"][:, 10:20, :, 0]) / 110).clip(-1, 1)
    v = np.maximum(cues[0], cues[1])
    if mode == "later":
        v = cues[2]
    if mode in ("cueperm", "visperm"):
        v = v[np.arange(len(v))[:, None], rotate(live)]
    if mode == "noise":
        v = v[:, :, 1:3]
    if mode.startswith("vis"):
        v = v[:, :, :1]
    features = []
    for j in (0, 5):
        k = slice(j, j + 5)
        weight = target[:, k] * live[:, k, None]
        if mode == "visattack" and j == 5:
            continue
        if mode == "visdefend" and j == 0:
            continue
        for m in (weight,) if mode == "visonly" else (weight, weight * speed[:, k]):
            features.append(((m[:, :, 1] - m[:, :, 0])[:, :, None] * v[:, k]).sum(1))
    return np.column_stack(features)


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(CHOICE) as a:
        s = f["s"]
        np.testing.assert_array_equal(s, a["s"])
        out = dict(s=s, site=a["site"])
        cues = contacts(z, f)
        base = features(f, "full")
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in (
                "pulse",
                "later",
                "cueperm",
                "visual",
                "visperm",
                "visattack",
                "visdefend",
                "visonly",
                "noise",
            ):
                x = np.c_[base, encode(f, cues, mode)]
                out[split + "_" + mode] = fit(x, a["site"], tr[:, s], te[:, s])
            out[split + "_full"] = a[split + "_full"]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
