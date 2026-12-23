"""Silent responder with the original holder still alive. Predict future
holder loss, trade, protection and survival from the same decision clock."""

import numpy as np
from crocoitereliefearly16 import OUT, ROOT, at, build, degrees, development, events, fit, g, sample, torch

FILE = ROOT / "crocoiteescrownet-ready-local.npz"
NAMES = ["hit", "kill", "trade", "dead", "loss", "quick", "saved", "costly"]


def prepare(z):
    a = build(z)
    count = events(z)
    r, u, v, h = [a[k] for k in ("r", "u", "v", "h")]

    def actor(w):
        return (z["r"][r].astype("int64") * 100 + w) * 10**7 + z["t"][r]

    keep = (z["x"][r, np.searchsorted(z["off"], h), u, 5] > 0) & ~a["prior"] & (count("shot", -1, h, actor(v)) == 0)
    for w in (u, v, a["i"]):
        keep &= count("dead", -1, h, actor(w)) == 0
    a["quiet"] = count("shot", -33, h, actor(v)) == 0
    a["index"] = np.arange(len(r))
    a = {k: x[keep] for k, x in a.items()}
    r, u, v, h, i = [a[k] for k in ("r", "u", "v", "h", "i")]
    with np.load(OUT / "popfire-local.npz") as f:
        rr, tm, sh, vic, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (gun == 1) & (sh >= 0) & (vic >= 0) & (sh // 5 != vic // 5)
    keys = np.sort((100 * rr[valid].astype(np.int64) + 10 * sh[valid] + vic[valid]) * 10**7 + tm[valid])
    base = (100 * z["r"][r].astype(np.int64) + 10 * i + u) * 10**7 + z["t"][r] + h
    fall = np.r_[keys, 10**18][np.searchsorted(keys, base + 1)] - base
    a["fall"] = fall
    y = a["y"]
    trade = y[:, 2] > 0
    assert (y[trade, 4] * y[trade, 1]).all() and (fall[trade] < a["kill"][trade]).all()
    end = np.minimum(128, np.minimum(z["remaining"][r], z["plant"][r] - z["t"][r] - 1))
    saved = (y[:, 1] > 0) & (count("dead", h, end, actor(u)) == 0)
    a["y"] = np.c_[y, saved, trade & (y[:, 3] > 0)]
    _, j, b, n = np.unique(r * 64 + h, return_index=True, return_inverse=True, return_counts=True)
    peer = j[b] + (np.arange(len(r)) - j[b] + 1) % n[b]
    assert (r[peer] == r).all() and (h[peer] == h).all()
    a["choice"] = n[b] > 1
    core, look, cues, move = [a.pop(k) for k in ("core", "look", "cues", "move")]

    def graph(t):
        rows = np.flatnonzero(h == t)
        s = r[rows]
        p, q, w = u[rows], v[rows], i[rows]
        idx = np.arange(len(s))
        x = at(z, t)[s]
        prev = at(z, t - 8)[s]
        ray = z["view"][s, np.searchsorted(z["hs"], t)]
        ang = degrees(x)
        aim = np.exp(-ang / 10) * ray * (x[:, :, 14, None] <= 0)

        def lookat(c, d):
            return aim[idx, c, d]

        incoming = aim[idx, :, q].copy()
        incoming[idx, w] = 0
        other = aim[idx, :, w].copy()
        other[idx, q] = 0
        other[idx, p] = 0
        gap = x[idx, q, :3] - x[idx, p, :3]
        left = x[idx, q, :3] - x[idx, w, :3]
        right = x[idx, p, :3] - x[idx, w, :3]
        cosine = (left * right).sum(1) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)).clip(1)
        collapse = np.linalg.norm(prev[idx, q, :3] - prev[idx, w, :3], axis=1) - np.linalg.norm(left, axis=1)
        return np.c_[
            lookat(p, w),
            lookat(w, p),
            ray[idx, w, p],
            ang[idx, w, p],
            ang[idx, p, w],
            x[idx, p, 14] > 0,
            x[idx, p, 7],
            np.linalg.norm(gap, axis=1),
            cosine,
            collapse,
            incoming.max(1),
            other.max(1),
            aim[idx, :, p].sum(1),
            aim[idx, w].sum(1),
            aim[idx, :, w].sum(1),
            lookat(w, p) * lookat(q, w),
        ]

    context = np.concatenate([graph(t) for t in (0, 8, 16, 24, 32)])
    assert (np.diff(h) >= 0).all()

    def design(mode):
        extra = context.copy()
        if mode == "static":
            extra[:, 9] = 0
        feats = np.c_[look, cues * (mode != "mute"), move * (mode != "static"), extra * (mode != "plain")]
        return np.c_[core, feats[peer] if mode == "peer" else feats].astype("f")

    return a, design


def train(x, y, tr, te):
    return np.mean([fit(x, y, tr, te, k, True).sum(0) for k in (918, 919)], 0)


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = prepare(z)
    r = a["r"]
    print(len(r), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "plain", "static", "mute", "peer", "direct"):
            y = a["y"] if mode != "direct" else a["y"][:, 2:3]
            p = train(design(mode), y, tr[:, r], te[:, r])
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
