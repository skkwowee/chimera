"""Estimate destination conditional on a plant using paired site differences."""

import numpy as np
from crocoitecorallabels16 import FILE as LABEL
from crocoitejasperprice16 import ROOT, ROUTE, development, g, sample, solve, torch, units
from crocoitejasperrace16 import rotate

FILE = ROOT / "crocoitecoralchoice-local.npz"


def features(f, mode):
    live = f["live"]
    held = f["held"][:, :, 0]
    i = np.arange(len(live))
    slot = held.argmax(1)
    if mode == "wrong":
        slot = rotate(live)[i, slot]
    route = f["dist"][:, :, :, int(mode == "straight")]
    old, d = route[:, :10], route[:, 10:20]
    if mode == "early":
        d = old
    speed = ((old - d) / 110).clip(-1, 1)
    if mode in ("still", "early"):
        speed *= 0
    if mode == "shuffle":
        speed = speed[i[:, None], rotate(live)]
    running = speed * live[:, :, None]
    near = np.exp(-d / 900) * live[:, :, None]
    owns = held.any(1)[:, None]
    carrier = np.where(owns, d[i, slot], route[:, 20]) * (owns | (f["drop"][:, 0:1] > 0))
    drive = running[i, slot] * owns
    cols = [carrier, np.exp(-carrier / 900), drive, drive * np.exp(-carrier / 900)]
    if mode == "team":
        cols = []
    if mode != "solo":
        for start in [0] if mode == "attack" else [0, 5]:
            a = near[:, start : start + 5]
            v = running[:, start : start + 5]
            cols.extend([a.max(1), a.sum(1), (a**2).sum(1), v.sum(1), (v * a).sum(1), (v * a).max(1)])
    board = np.stack(cols, 2)
    return board[:, 1] - board[:, 0]


def fit(x, y, tr, te):
    out = np.zeros(len(y))
    x = units(x)
    target = units(y == 1)[None, :, None]
    for lo in range(0, len(tr), 12):
        idx, j = np.where(te[lo : lo + 12])
        w = units(tr[lo : lo + 12] & (y != 2))[:, :, None]
        sd = ((w.transpose(1, 2) @ x.square()) / w.sum(1, keepdim=True)).sqrt().clamp_min(0.01)
        z = torch.cat([torch.ones_like(w), (x / sd).clamp(-5, 5)], 2)
        beta = solve(z, target, w, 12)
        out[j] = (z[idx, j, None] @ beta[idx]).sigmoid().cpu().numpy().ravel()
    assert ((out > 0) & (out < 1)).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(LABEL) as a:
        s = f["s"]
        np.testing.assert_array_equal(s, a["s"])
        out = dict(s=s, site=a["site"])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "still", "early", "wrong", "shuffle", "solo", "attack", "team", "straight"):
                out[split + "_" + mode] = fit(features(f, mode), a["site"], tr[:, s], te[:, s])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
