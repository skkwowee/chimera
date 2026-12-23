"""Forecast exposure before contact and damage ordering at +32.
Every input uses the earlier Azurite design. Sight sequences after
the read are labels only."""

import numpy as np
from crocoiteazuriteduel16 import data, development, fit, g, torch
from crocoitelapislabel16 import FILE as LABEL
from crocoitelapislabel16 import ROOT, sample

FILE = ROOT / "crocoitelapisnet-local.npz"
NAMES = [
    "view",
    "sustain",
    "free",
    "lead",
    "hit",
    "first",
    "early",
    "later",
    "kill",
    "safe",
    "trade",
    "convert",
    "untracked",
    "answer",
    "cover",
]


def labels(a):
    off = a["off"]
    hit = a["hit"]
    back = a["back"]
    before = off[None] < hit[:, None]
    seen = a["look"] & before
    new = seen[:, 1:].any(1)
    sustain = (seen[:, 1:] & seen[:, :-1]).any(1)
    guard = a["guard"]
    rival = a["reply"]
    free = (seen & ~guard & ~rival)[:, 1:].any(1)
    lead = (seen & (off[None] + 16 <= hit[:, None])).any(1)
    kill = a["kill"] < 999
    trade = a["trade"] > 0
    anyhit = hit < 999
    first = hit < back
    response = (back > hit) & (back - hit <= 64) & (back < 999)
    cover = (seen & a["support"]).any(1) & anyhit
    return np.c_[
        new,
        sustain,
        free,
        lead,
        anyhit,
        first,
        hit <= 64,
        a["late"] < 999,
        kill,
        kill & ~trade,
        trade,
        anyhit & seen.any(1),
        anyhit & ~seen.any(1),
        response,
        cover,
    ].astype("f")


def build(z):
    b, make = data(z)
    with np.load(LABEL) as a:
        for k in ("s", "q", "u", "v"):
            np.testing.assert_array_equal(b[k], a[k])
        b["y"] = labels(a)
    return b, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, make = build(z)
    s = out["s"][out["q"]]
    print(out["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "mute", "solo", "wrong", "silent", "stale", "reverse", "direct"):
            if split != "strict" and mode not in ("full", "base", "mute", "direct", "solo"):
                continue
            x = make(mode)
            y = out["y"].copy()
            if mode == "direct":
                y[:, [0, 1, 2, 3, 11, 12, 14]] = 0
            out[split + "_" + mode] = fit(x, y, tr[:, s], te[:, s], 617, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
