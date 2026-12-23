"""Forecast all ten players at a fixed landmark after a fresh injury.
Both participants are alive at the original hit and the injured player
has a teammate. At +32 keep active preplant fights with both teams alive,
even if either original participant died. Score narrower groups separately.
Training uses opening death and return kill, then remaining casualties.
No future event or future survival is used as a feature.
"""

import time

import numpy as np
from adamitenet16 import rotate
from crocoitearcview16 import development, forward, g, k, m, read
from linaritefield16 import ROOT, targets, tensor, torch, train

FILE = ROOT / "crocoiteaidnet-roster-local.npz"


def keys(r, t, i, j):
    return (100 * r.astype(np.int64) + 10 * i + j) * 10**7 + t


def sample():
    z = read()
    with np.load(m.OUT / "refugeally-local.npz") as f:
        ix = keys(z["r"], z["tick"], z["i"], z["j"])
        sort = np.argsort(ix)
        goal = keys(f["r"], f["tick"], f["i"], f["j"])
        q = sort[np.searchsorted(ix[sort], goal)]
        np.testing.assert_array_equal(ix[q], goal)
        x = z["x"][q][:, np.searchsorted(z["off"], [0, 16, 32])]
        live = x[:, 2, :, 5] > 0
        keep = live[:, :5].any(1) & live[:, 5:].any(1) & (z["tick"][q] + 32 < z["plant"][q]) & (z["remaining"][q] >= 32)
        data = {name: z[name][q][keep] for name in ("r", "tick", "i", "j", "start", "dmg")}
        data.update(x=x[keep], live=live[keep], clear=f["clear"][keep], angle=f["angle"][keep])
    data["t"] = data["tick"] + 32
    c = k.events()
    at = (100 * data["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + data["t"][:, None]
    data["die"] = forward(c, at, "dead")
    data["hurt"] = forward(c, at, "take")
    return data


def design(z):
    x = z["x"][:, 2]
    live = z["live"]
    row = np.arange(len(x))[:, None]
    slot = np.arange(10)
    at = (100 * z["r"][:, None].astype(np.int64) + slot) * 10**7 + z["t"][:, None]
    c = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, u, _, _, kind, _ = f["events"].T
        ok = (u >= 0) & (kind == 3)
        c["step"] = np.sort((100 * r[ok].astype(np.int64) + u[ok]) * 10**7 + t[ok])

    def recent(key, delay):
        v = c[key]
        clock = at - delay
        hi = np.searchsorted(v, clock, "right")
        lo = np.searchsorted(v, clock - 32, "right")
        lag = np.where(hi > 0, clock - v[(hi - 1).clip(0)], 999).clip(0, 999)
        return np.stack([np.exp(-lag / 12), (hi - lo).clip(0, 6) / 4], 2)

    def cues(delay):
        return np.concatenate([recent(key, delay) for key in ("shot", "take", "give", "step")], 2)

    present, past = cues(0), cues(32)
    peer = rotate(live)
    vel = (x[:, :, :3] - z["x"][:, 1, :, :3]) / 16
    vel[np.linalg.norm(vel, axis=2) > 5] = 0
    speed = np.linalg.norm(vel, axis=2)
    unit = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 4500,
            x[:, :, 8].clip(0, 30) / 30,
            x[:, :, 9],
            x[:, :, 10],
            x[:, :, 11],
            x[:, :, 14] > 0,
            slot == z["i"][:, None],
            slot == z["j"][:, None],
            speed / 4,
        ],
        2,
    )
    a, b = np.indices((5, 5)).reshape(2, -1)
    b += 5
    valid = live[:, a] & live[:, b]

    def edge(i, j, when):
        link = z["clear"][:, when, i, j]
        angle = z["angle"][:, when, i, j]
        return np.stack([link, link * np.exp(-angle / 6), np.exp(-angle / 20)], 2)

    def pair(i, j):
        delta = x[:, j, :3] - x[:, i, :3]
        length = np.linalg.norm(delta, axis=2).clip(1)
        closing = (delta * vel[:, i]).sum(2) / length
        return np.c_[np.exp(-length / 800).reshape(-1), closing.reshape(-1) / 4].reshape(len(x), 25, 2)

    base = np.concatenate([unit[:, a], unit[:, b], pair(a, b), pair(b, a)], 2)

    def make(name):
        history = present.copy()
        if name == "older":
            history = past
        if name == "wrong":
            history = present[row, peer]
        if name in ("plain", "geometry"):
            history *= 0
        if name == "silent":
            history[:, :, [0, 1, 6, 7]] = 0
        if name == "steps":
            history[:, :, :6] = 0
        if name == "fire":
            history[:, :, 6:] = 0
        if name == "noally":
            allies = (slot // 5 == z["j"][:, None] // 5) & (slot != z["j"][:, None])
            history[allies] = 0
        lines = np.concatenate([edge(i, j, h) for h in (2, 1) for i, j in ((a, b), (b, a))], 2)
        if name == "plain":
            lines *= 0
        if name == "stale":
            lines[:, :, :6] = lines[:, :, 6:]
        if name == "single":
            lines[:, :, 6:] = 0
        out = np.concatenate([base, lines, history[:, a], history[:, b]], 2)
        assert np.isfinite(out).all()
        return tensor((out * valid[:, :, None]).astype("f"))

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = design(z)
    a, b, *_, dead = targets(z)
    y = tensor(np.stack([(z["hurt"] <= 16) & z["live"], (z["hurt"] <= 64) & z["live"], dead], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    print("rows", len(a), len(np.unique(z["r"])), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("plain", "geometry", "full", "wrong", "older", "silent", "noally", "stale", "single", "fire"):
            if split != "strict" and name not in ("plain", "geometry", "full", "wrong", "noally"):
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, 10:21].sum(1), 1, atol=2e-6)
            assert p[:, :10][~z["live"]].max() < 1e-6
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
