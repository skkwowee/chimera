"""Anonymous site arrival and impact C4 holder. Strictly preplant
at +16 ticks. No inventory from subsequent readings is used.
"""

import numpy as np
from aragoniteitem16 import FILE as KIT
from crocoitebuysite16 import approach, fit
from crocoitepulsenet16 import ROOT, at, degrees, development, eligible, events, g, rotate, sample, tensor, torch
from crocoitepulserays16 import refresh

FILE = ROOT / "crocoitemapsitenet-objective-local.npz"


def cohort(z):
    return eligible(z) & (z["plant"] > z["t"] + 16)


def inventory(z):
    q = np.flatnonzero(cohort(z))
    with np.load(KIT) as f:
        ids = np.flatnonzero(f["age"] == 0)
        ix = f["r"][ids].astype(np.int64) * 10**7 + f["tick"][ids]
        order = np.argsort(ix)
        goal = z["r"][q].astype(np.int64) * 10**7 + z["t"][q]
        pos = order[np.searchsorted(ix[order], goal)]
        np.testing.assert_array_equal(ix[pos], goal)
        return f["kit"][ids[pos]]


def design(d, z):
    use = cohort(z)
    q = np.flatnonzero(use)
    a = at(z, 16)
    live = a[:, :, 5] > 0

    def route(h):
        return approach(d, dict(x=at(z, h)[:, None].repeat(2, axis=1), r=z["r"], live=live))[use]

    now, mid, past = map(route, (16, -1, -32))
    kit = inventory(z)
    a = a[use]
    live = live[use]
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    clear = refresh(z)[use, 1, :, :, 0] & opp
    aim = clear * np.exp(-degrees(a) / 10) * (a[:, :, 14, None] <= 0)
    count = events(z)
    current = np.stack([count(k, 0, 16)[use].clip(0, 3) / 2 for k in ("shot", "step", "give", "take")], 2)
    state = np.stack(
        [
            live,
            a[:, :, 5] / 100,
            a[:, :, 6] / 100,
            a[:, :, 7] / 4500,
            a[:, :, 8].clip(0, 30) / 30,
            a[:, :, 9],
            a[:, :, 11],
            a[:, :, 14] > 0,
            np.arange(10) == z["i"][q, None],
            np.arange(10) == z["j"][q, None],
        ],
        2,
    )
    exposure = np.stack([clear.any(1), clear.any(2), aim.max(1), aim.max(2)], 2)
    t = (z["t"][use] + 16 - z["start"][use]) / 6400
    base = np.c_[np.ones(len(q)), t, t * t, z["j"][use] < 5, z["dmg"][use] / 100]
    for p in (live, state[:, :, 1], state[:, :, 3]):
        base = np.c_[base, (p[:, :5] * live[:, :5]).sum(1) / 4, (p[:, 5:] * live[:, 5:]).sum(1) / 4]
    peer = rotate(live)
    row = np.arange(len(q))[:, None]

    def make(name):
        k = int(name == "line")
        u, v, w = [arr[:, :, :, k] for arr in (now, mid, past)]
        if name == "wrong":
            u, v, w = [arr[row, peer] for arr in (u, v, w)]
        if name == "static":
            v = w = u
        if name == "old":
            u = v = w
        if name == "none":
            u = v = w = u * 0
        signals = current.copy()
        if name == "mute":
            signals[:, :, :2] = 0
        sight = exposure if name != "blind" else exposure * 0
        bomb = np.stack([kit[:, :, 0] > 0, kit[:, :, 12] == 3], 2)
        if name == "noholder":
            bomb[:] = False
        if name == "noselect":
            bomb[:, :, 1] = False
        if name == "swap":
            bomb = bomb[row, peer]
        unit = np.concatenate([state, sight, signals, bomb], 2)
        delta = (u - v).clip(-0.2, 0.2) * 6
        drift = (u - w).clip(-0.3, 0.3) * 3
        geo = np.stack([u, u**3, delta, drift, u * bomb[:, :, 0, None], u * bomb[:, :, 1, None]], 3)
        features = np.concatenate([np.repeat(unit[:, :, None], 2, 2), geo], 3)
        return tensor((features * live[:, :, None, None]).transpose(0, 2, 1, 3).astype("f"))

    return make, tensor(base.astype("f"))


def main():
    torch.use_deterministic_algorithms(True)
    d, z = development()[0], sample()
    use = cohort(z)
    make, c = design(d, z)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    y = tensor(d.win.to_numpy()[save["r"]].astype("f"))
    plant = tensor((z["plant"][use] - save["t"] - 16 <= 768).astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), save["r"]):
        for mode in (
            "full",
            "direct",
            "none",
            "wrong",
            "old",
            "static",
            "line",
            "swap",
            "noholder",
            "noselect",
            "blind",
            "mute",
        ):
            if split != "strict" and mode not in ("full", "direct", "noholder", "static", "swap"):
                continue
            x = make(mode)
            p = np.mean([fit(x, c, y, plant, tr, te, seed, mode) for seed in (901, 902, 903)], 0)
            save[split + "_" + mode] = p[:, :1] if mode == "direct" else p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
