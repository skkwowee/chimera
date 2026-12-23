"""Link the same opponent across successive aim and teammate attention graphs.
Use the +32 update after the original five-on-five gunshot. Keep exposures
to living opponents only. Never feed a later pose into this forecast."""

import numpy as np
from crocoiteonairten16 import ROOT, at, degrees, development, fit, g, prepare, sample, torch

FILE = ROOT / "crocoitereliefnet-graph-local.npz"


def features(z):
    original, arm = prepare(z)
    select = original["h"] == 32
    s = original["s"][select]
    keep = select[original["q"]]
    q = np.searchsorted(np.flatnonzero(select), original["q"][keep])
    u = original["u"][keep]
    live = at(z, 32)[s, :, 5] > 0
    np.testing.assert_array_equal(np.where(live), (q, u))
    frames = []
    for h in (0, 16, 24, 32):
        x = at(z, h)[s]
        ray = z["view"][s, np.searchsorted(z["hs"], h)]
        valid = live[:, :, None] & live[:, None, :]
        aim = np.exp(-degrees(x) / 12) * ray * (x[:, :, 14, None] <= 0) * valid
        frames.append(aim)
    _, first, idx, n = np.unique(q * 2 + u // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = first[idx] + (np.arange(len(q)) - first[idx] + 1) % n[idx]
    other = np.broadcast_to(np.arange(10), live.shape).copy()
    other[q, u] = u[peer]

    def make(mode):
        parts = [arm("full")[keep]]
        now = frames[-1]

        def support(a):
            return a.sum(1)[:, None, :] - a

        def swap(v):
            return np.take_along_axis(v, other[:, None, :], axis=2)

        for j, h in enumerate(frames[:3]):
            old = now if mode == "copy" else h
            if mode == "shuffle":
                old = swap(old)
            if mode == "reverse":
                old = frames[2 - j]
            if mode == "last":
                old = frames[2]
            then = support(old)
            after = support(now)
            if mode == "wrong":
                then, after = swap(then), swap(after)
            drop = (old - now).clip(0)
            rise = (now - old).clip(0)
            change = (after - then).clip(0)
            incoming = now.transpose(0, 2, 1)
            cols = [
                old,
                old.transpose(0, 2, 1),
                old * now,
                drop,
                rise,
                drop * after,
                drop * change,
                drop * incoming,
                drop * incoming * (1 - after.clip(0, 1)),
                rise * then,
                rise * (then - after).clip(0),
                incoming * change,
                old * then,
                now * after,
            ]
            mat = np.column_stack([v.max(2)[q, u] for v in cols])
            if mode == "zero":
                mat *= 0
            if mode == "solo":
                mat[:, 5:] = 0
            if mode == "peer":
                mat = mat[peer]
            parts.append(mat)
        return np.column_stack(parts).astype("f")

    return dict(s=s, q=q, u=u, y=original["y"][keep]), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = features(z)
    s = a["s"][a["q"]]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "zero", "copy", "shuffle", "wrong", "solo", "peer", "reverse", "last", "direct"):
            if split != "strict" and mode in ("direct", "last", "reverse", "peer"):
                continue
            x = make(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed).sum(0) for seed in (701, 702)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
