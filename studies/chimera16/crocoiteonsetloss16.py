"""At injury, condition individual death and trade forecasts on
reported damage. A trade is a strictly later ally kill on the
shooter after that shooter killed the victim, both within two seconds.
Only recorded damage at impact, not deaths or future HP, enters.
"""

import time

import numpy as np
from crocoiteonsethead16 import ROOT, at, detail, development, fit, g, sample, targets, tensor, torch
from crocoiteonsetnet16 import m, rotate

FILE = ROOT / "crocoiteonsetloss-trade-local.npz"


def exchange(z):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, u, v, _, kind, _ = f["events"].T
    valid = (u >= 0) & (v >= 0) & (u // 5 != v // 5) & (kind == 1)
    clock = np.sort((r[valid].astype(np.int64) * 100 + u[valid] * 10 + v[valid]) * 10**7 + t[valid])

    def first(i, j):
        q = (z["r"][:, None].astype(np.int64) * 100 + 10 * i + j) * 10**7 + z["t"][:, None]
        return np.append(clock, 10**17)[np.searchsorted(clock, q)] - q

    source = z["i"][:, None]
    hit = first(source, z["j"][:, None])
    back = first(np.arange(10), source)
    # Exclude delayed retaliation by the victim and posthumous
    # projectiles from teammates already dead before the cue.
    ally = z["live"] & (np.arange(10) != z["j"][:, None]) & (np.arange(10) // 5 == z["j"][:, None] // 5)
    trade = (hit < back) & (back <= 128) & ally
    return trade, hit[:, 0] <= 128


def enrich(z):
    raw = detail(z)
    r = np.arange(len(z["r"]))
    slot = np.arange(10)
    victim = z["j"]
    pose = at(z, -1)
    hp = pose[r, victim, 5]
    dmg = z["dmg"]
    after = np.maximum(0, hp - dmg)
    a = np.stack([dmg / 100, after / 100, dmg >= hp], 1)
    peer = rotate(z["live"])

    def make(mode):
        x, e = raw(mode)
        role = slot == victim[:, None]
        if mode == "wrongdamage":
            role = slot == peer[r, victim][:, None]
        extra = role[:, :, None] * a[:, None, :]
        if mode == "hidden":
            extra *= 0
        if mode == "flag":
            extra[:, :, :2] = 0
        return torch.cat([x, tensor(extra.astype("f"))], 2), e

    return make


def main():
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    d = development()[0]
    z = sample()
    make = enrich(z)
    obs = targets(z)[0]
    trade, kill = exchange(z)
    obs[:, :, 5] = trade
    assert (trade.sum(1) <= 1).all()
    print("trade", trade.sum(), "kills", kill.sum(), flush=True)
    y = tensor(obs.astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("hidden", "full", "flag", "wrongdamage", "noactor", "mute", "independent"):
            if split != "strict" and mode not in ("hidden", "full", "flag"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (811, 812, 813)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + mode] = p
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
