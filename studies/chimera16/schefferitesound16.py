"""Schefferite. Directed reactions to firearm and step reports.

Use the latest report per emitter 8 to 48 ticks before a miss.
Approximate the emitter's location and listener yaw from the last
pose strictly before the emission in the same sampling window, at
most 16 ticks old. Compare to the most recent pose at the query.
Restrict distance at emission to 1100 units for steps and 2000 for
firearms. Evaluate both directions of the focal duel and every
friendly teammate with each foe. These are demo proxies only.
No listener receipts, occlusion model for sound or evidence of intent.

History matches all reports and ranges, but omits the turn features.
Old uses emissions 40 to 80 ticks before the miss with their actual
start positions. Wrong rotates reports and response features between live rivals.
All use the same current and previous estimated screen cues. Fixed
architecture and seeds, development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from johannsenitegear16 import strength
from johannsenitenet16 import ROOT, data, development, fit, g, m, tensor, torch
from schefferitenet16 import features

FILE = ROOT / "schefferitesound-response-local.npz"


def sound(z):
    r, t, u, ok = (z[k] for k in ("r", "t", "u", "ok"))
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tt, src, dst, gun, kind, _ = f["events"].T
    with np.load(m.OUT / "demosound-local.npz") as f:
        z["available"] = f["available"][r]
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        key = f["r"] * 10**7 + f["tick"]
        stamp = r * 10**7 + t
        a = np.searchsorted(key, stamp, side="right") - 1
        off = f["off"]
        x = f["x"]
    current = np.searchsorted(off, stamp - key[a], side="right") - 1
    np.testing.assert_array_equal(stamp - key[a] - off[current], z["age"])
    pose = x[a, current]
    slots = np.arange(10)[None, :]
    probes = (r[:, None] * 100 + slots) * 10**7 + t[:, None]
    dead = (kind == 1) & (dst >= 0)
    falls = np.sort((rr[dead].astype(np.int64) * 100 + dst[dead]) * 10**7 + tt[dead])
    j = np.searchsorted(falls, probes, side="right") - 1
    live = (pose[:, :, 5] > 0) & ~((j >= 0) & (probes - falls[j.clip(0)] <= z["age"][:, None]))
    foe = 5 * (u[:, None] < 5) + np.arange(5)
    ix = np.arange(len(r))[:, None]
    np.testing.assert_array_equal(live[ix, foe], ok)

    def reports(step, shift):
        use = (src >= 0) & ((kind == 3) if step else ((kind == 2) & (gun == 1)))
        times = np.sort((rr[use].astype(np.int64) * 100 + src[use]) * 10**7 + tt[use])
        pos = np.searchsorted(times, probes - 8 - shift, side="right") - 1
        lag = probes - times[pos.clip(0)]
        good = live & (pos >= 0) & (lag <= 48 + shift)
        before = stamp[:, None] - lag - key[a, None]
        b = np.searchsorted(off, before) - 1
        good &= (b >= 0) & (before - off[b] <= 16)
        h, s = np.where(good)
        base = x[a[h], b[h, s]]
        assert (off[b[h, s]] < off[current[h]]).all()
        target = base[np.arange(len(s)), s, :3]

        def error(loc):
            delta = target[:, None] - loc[:, :, :3]
            angle = np.degrees(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
            return np.abs((angle - loc[:, :, 3] + 180) % 360 - 180)

        start = error(base)
        end = error(pose[h])
        distance = np.linalg.norm(target[:, None] - base[:, :, :3], axis=2)
        active = (s[:, None] // 5 != slots // 5) & live[h] & (distance <= (1100 if step else 2000))
        q, v = np.where(active)
        row, source = h[q], s[q]
        beta = np.exp(-start[q, v] / 15)
        alpha = np.exp(-end[q, v] / 15)
        values = np.c_[np.ones(len(q)), np.exp(-(lag[row, source] - shift) / 24), beta, alpha, (alpha - beta).clip(0)]
        bank = np.zeros((len(r), 5, 4, 5), "f")
        # For a given rival, distinguish reports to/from shooter or another ally.
        enemy = source // 5 != u[row] // 5
        other = np.where(enemy, source, v)
        friend = np.where(enemy, v, source)
        role = enemy.astype(int) + 2 * (friend != u[row])
        np.maximum.at(bank, (row, other % 5, role), values)
        return bank.reshape(*ok.shape, -1)

    step = reports(True, 0)
    shot = reports(False, 0)
    z["step"] = step[:, :, ::5].any(2)
    z["gun"] = shot[:, :, ::5].any(2)
    both = np.concatenate([step, shot], 2)
    old = np.concatenate([reports(True, 32), reports(False, 32)], 2)
    rank = ok.cumsum(1) - 1
    perm = np.argsort(~ok, axis=1, kind="stable")[ix, (rank - 1) % ok.sum(1, keepdims=True)]
    print("sound coverage", z["available"].sum(), z["step"].any(1).sum(), z["gun"].any(1).sum(), flush=True)
    return dict(
        quiet=both * 0,
        history=both * (np.arange(40) % 5 < 2),
        both=both,
        gun=both * (np.arange(40) >= 20),
        step=both * (np.arange(40) < 20),
        old=old,
        wrong=both[ix, perm],
    )


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = data(d)
    z["margin"] = strength(z)
    track = features(z)["track"]
    add = sound(z)
    y = tensor(z["y"])
    w = tensor(z["win"].astype("f"))

    def design(k):
        extra = np.concatenate([track, np.broadcast_to(z["margin"][:, None], (*z["ok"].shape, 2)), add[k]], 2)
        return tensor(np.concatenate([x["support"], extra * z["ok"][:, :, None]], 2).astype("f"))

    save = {k: z[k] for k in ("r", "t", "u", "available", "step", "gun")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for tag in ("quiet", "history", "gun", "step", "both"):
            if split != "strict" and tag == "step":
                continue
            v = dict(real=design(tag))
            if tag == "both" and split == "strict":
                v.update(wrong=design("wrong"), old=design("old"))
            results = [fit(v, y, w, tr, te, "named", seed) for seed in (461, 462)]
            for key in v:
                p = np.mean([b[key] for b in results], axis=0)
                np.testing.assert_allclose(p[:, :28].reshape(-1, 4, 7).sum(2), 1, atol=1e-6)
                save[split + "_" + (tag if key == "real" else key)] = p
                print(split, tag, key, ((1 - p[:, 21] - (z["y"][:, 3] > 0).astype(float)) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
