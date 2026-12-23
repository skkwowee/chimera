"""Update a nonfatal preplant report after 16 ticks of mutual survival."""

import numpy as np
from crocoiteonsetnet16 import events
from crocoitepulserays16 import refresh
from crocoiteroleclock16 import fit, labels, timing
from crocoiterolenet16 import ROOT, at, degrees, development, g, rays, rotate, sample, tensor, torch

FILE = ROOT / "crocoitepulsenet-clock-local.npz"


def eligible(z):
    s, v = timing(z)
    q = np.arange(len(s))
    return (s > 16) & (v > 16) & (z["dmg"] < at(z, -1)[q, z["j"], 5])


def design(z):
    q = np.flatnonzero(eligible(z))
    row = np.arange(len(q))
    i, j = z["i"][q], z["j"][q]
    slot = np.arange(10)
    roles = np.stack([slot == i[:, None], slot == j[:, None]], 2)
    count = events(z)
    side = slot // 5
    opposed = side[:, None] != side
    obs = np.concatenate([rays(z)[q, 2:], refresh(z)[q]], 1)

    def frame(h, k):
        a = at(z, h)[q].copy()
        if h == -1:
            a[row, j, 5] -= z["dmg"][q]
        live = a[:, :, 5] > 0
        dist = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
        aim = degrees(a)
        clear = obs[:, k, :, :, 0]
        visible = clear & opposed & (a[:, :, 14, None] <= 0)
        line = visible * np.exp(-aim / 10)
        fine = visible * np.exp(-aim / 2.5)
        edge = np.stack(
            [
                np.broadcast_to(opposed, dist.shape),
                np.exp(-dist / 850),
                np.exp(-aim / 10),
                np.exp(-aim.transpose(0, 2, 1) / 10),
                clear,
                obs[:, k, :, :, 1],
                line,
                line.transpose(0, 2, 1),
                fine,
                fine.transpose(0, 2, 1),
            ],
            3,
        )
        node = np.stack(
            [
                live,
                a[:, :, 5] / 100,
                a[:, :, 6] / 100,
                a[:, :, 7] / 4500,
                a[:, :, 8].clip(0, 30) / 30,
                a[:, :, 9],
                a[:, :, 10],
                a[:, :, 11],
                a[:, :, 14] > 0,
                np.broadcast_to(side, live.shape),
            ],
            2,
        )
        return node, edge

    orig, mid, last = [frame(h, k) for k, h in enumerate((-1, 8, 16))]
    for n, _e in (orig, mid, last):
        assert n[row, i, 0].all() and n[row, j, 0].all()
    peer = rotate(last[0][:, :, 0] > 0)

    def cues(a, b):
        return np.stack([count(k, a, b)[q].clip(0, 4) / 2 for k in ("give", "take", "shot", "step")], 2)

    hist = cues(-17, -1)
    post = cues(0, 16)

    def make(mode):
        n, e = last
        before = orig[1]
        half = mid[1]
        cur = post.copy()
        past = hist.copy()
        if mode == "frozen":
            n, e = orig
            half = before
            cur *= 0
        if mode == "stale":
            e = before
            half = before
        if mode == "flat":
            half = before = e
        if mode == "wrong":
            e = e[row[:, None, None], peer[:, :, None], peer[:, None, :]]
            half = half[row[:, None, None], peer[:, :, None], peer[:, None, :]]
        if mode == "actor":
            f = roles.any(2)
            use = (f[:, :, None] & f[:, None, :])[:, :, :, None]
            e = np.where(use, e, before)
            half = np.where(use, half, before)
        if mode == "prior":
            n = orig[0]
            cur *= 0
        if mode == "silent":
            cur[:, :, 2:] = 0
            past[:, :, 2:] = 0
        if mode == "nosignal":
            cur *= 0
            past *= 0
        if mode == "older":
            cur = past.copy()
        if mode == "swap":
            cur = cur[row[:, None], peer]
        dmg = roles[:, :, 1] * z["dmg"][q, None] / 100
        # Keep role flags in slots 22/23 for both graph heads.
        node = np.concatenate(
            [n, past, cur, dmg[:, :, None], np.zeros((*dmg.shape, 3)), roles, np.zeros((*dmg.shape, 1))], 2
        )
        edge = np.concatenate([e, half[:, :, :, 4:], before[:, :, :, 4:]], 3)
        if mode == "blind":
            edge[:, :, :, 4:] = 0
        return tensor(node.astype("f")), tensor(edge.astype("f"))

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    use = eligible(z)
    make = design(z)
    y = tensor(labels(z)[use])
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in (
            "full",
            "direct",
            "frozen",
            "stale",
            "prior",
            "wrong",
            "actor",
            "silent",
            "blind",
            "flat",
            "swap",
            "older",
            "nosignal",
        ):
            if split != "strict" and mode not in ("full", "direct", "frozen", "stale", "actor", "silent"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (34, 35)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, p.shape, flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
