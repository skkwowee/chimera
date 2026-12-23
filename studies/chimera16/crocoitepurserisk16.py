"""Predict which player leaves the board in the first two gun losses.
All valuation features use only the current state."""

import numpy as np
from crocoitefrontten16 import fit
from crocoiteglanceboard16 import ROOT, development, g, labels, links, matrices, relations, rotate, sample, torch

FILE = ROOT / "crocoitepurserisk-victims-local.npz"


def losses(z, a):
    s = a["s"]
    key = z["r"].astype(np.int64) * 10**7 + z["t"]
    order = np.argsort(key)
    clocks = np.r_[key[order], 10**18, 10**18]
    pos = np.searchsorted(clocks, key[s], "right")
    victims = np.r_[z["w"][order], -1, -1]
    slot = np.arange(10)
    first = (a["path"] > 0) & (a["path"] < 7)
    second = (a["path"] >= 3) & (a["path"] < 7)
    one = (victims[pos, None] == slot) & first[:, None]
    two = (victims[pos + 1, None] == slot) & second[:, None]
    assert not (one & two).any()
    return one, two


def build(z, a):
    s = a["s"]
    x = z["x"][s, 4]
    mask, aux, design = matrices(z, a)
    live = mask.any(2)
    q, w = np.where(live)
    one, two = losses(z, a)
    assert not ((one | two) & ~live).any()
    y = np.stack([one | two, one, two, one & (a["lag"] <= 32)[:, None]], 2)[q, w]
    base = design("full")
    rel = relations(z, s)("full")
    link = links(z, s)("both")
    state = np.concatenate([base, rel, link], 2)
    pack = np.stack([live[:, :5].sum(1), live[:, 5:].sum(1)], 1)
    clock = (z["t"][s] - z["start"][s]) / 6400
    side = np.arange(10) < 5
    health = x[:, :, 5] / 100
    gear = x[:, :, 7] / 4500
    armor = x[:, :, 6] / 100
    extra = np.stack([health, gear, armor, gear * health, health < 0.35, gear < 0.5], 2) * live[:, :, None]
    roster = np.c_[pack, clock, clock**2, extra[:, :5].sum(1), extra[:, 5:].sum(1)]
    donor = rotate(live)

    def make(mode):
        raw = state.copy()
        if mode == "swap":
            raw[q, w] = state[q, donor[q, w]]
        if mode == "base":
            raw[:, :, base.shape[2] :] = 0
        if mode == "mute":
            raw[:, :, : base.shape[2]] = design("mute")

        def pool(m):
            return (raw * m[:, :, None]).sum(1)

        t = pool(live & side)
        c = pool(live & ~side)
        return np.c_[
            raw[q, w],
            roster[q],
            (t + c)[q] * (mode != "alone"),
            (t - c)[q] * np.where(w[:, None] < 5, 1, -1) * (mode != "alone"),
        ].astype("f")

    return dict(q=q, w=w, y=y.astype("f"), s=s), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    bank, make = build(z, a)
    u = bank["s"][bank["q"]]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "alone", "swap", "mute"):
            if split != "strict" and mode in ("swap", "mute"):
                continue
            bank[split + "_" + mode] = fit(make(mode), bank["y"], tr[:, u], te[:, u], 417, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
