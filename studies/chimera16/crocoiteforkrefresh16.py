"""Conditional refresh on surviving boards with no intervening gun kill.
Keep the original four-second deadline for all decisions."""

import numpy as np
from crocoiteforknet16 import ROOT, development, features, fit, g, labels, sample, torch

FILE = ROOT / "crocoiteforkrefresh-updates-local.npz"


def landmark(z, h):
    if not h:
        return z
    a = dict(z)
    a["t"] = z["t"] + h
    a["x"] = z["x"].copy()
    a["x"][:, 1] = z["x"][:, np.searchsorted(z["off"], h - 16)]
    a["x"][:, 4] = z["x"][:, np.searchsorted(z["off"], h)]
    for name in ("view", "veil", "moves"):
        a[name] = np.broadcast_to(z[name][:, np.searchsorted(z["hs"], h), None], z[name].shape)
    return a


def boards(z):
    base = labels(z, 256)
    s = base["s"]
    old = features(z, s)
    banks = []
    for h in (0, 16, 32):
        current = landmark(z, h)
        live = current["x"][s, 4, :, 5] > 0
        mask = (base["lag"] > h) & (z["t"][s] + h < z["plant"][s]) & (z["remaining"][s] > h)
        mask &= live[np.arange(len(s)), z["p"][s]] & live[:, :5].any(1) & live[:, 5:].any(1)
        a = {k: v[mask] for k, v in base.items()}
        a["lag"] = np.where(a["lag"] < 999, a["lag"] - h, 999)
        a["nxt"] = np.where(a["nxt"] < 999, a["nxt"] - h, 999)
        a.update(h=np.full(mask.sum(), h), idx=np.flatnonzero(mask))
        now = features(current, a["s"]) if h else old
        for mode in ("full", "static", "mute", "prior", "wrong"):
            a["x_" + mode] = now(mode).astype("f")
        a["x_old"] = old("full")[mask].astype("f")
        banks.append(a)
    return {k: np.concatenate([b[k] for b in banks]) for k in banks[0]}


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = boards(z)
    s = a["s"]
    base = a["x_old"]
    print(len(s), np.bincount(a["h"]), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "old", "history", "static", "mute", "prior", "wrong"):
            if split != "strict" and mode in ("wrong", "prior", "static"):
                continue
            x = a["x_full" if mode == "history" else "x_" + mode]
            # History keeps the same feature width as each control.
            x = np.c_[x, (x - base) * (mode == "history"), a["h"]].astype("f")
            a[split + "_" + mode] = fit(x, a, tr[:, s], te[:, s], 757, mode)
            print(split, mode, flush=True)
    np.savez(FILE, **{k: v for k, v in a.items() if not k.startswith("x_")})


if __name__ == "__main__":
    main()
