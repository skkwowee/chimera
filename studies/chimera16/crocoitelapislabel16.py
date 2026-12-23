"""Timing labels for each directed opposing pair. Search strictly
after +32. A lead requires a sample strictly before first gun damage."""

import numpy as np
from crocoiteazuriteduel16 import FILE as DUEL
from crocoiteazuriteduel16 import OUT
from crocoitelapisray16 import FILE as RAY
from crocoitelapisray16 import ROOT, sample

FILE = ROOT / "crocoitelapislabel-local.npz"


def times(z, a):
    q, u, v = a["q"], a["u"], a["v"]
    s = a["s"][q]
    t0 = z["t"][s]
    rr = z["r"][s].astype(np.int64)
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    ok = (src >= 0) & (dst >= 0) & (gun == 1) & (src // 5 != dst // 5)

    def first(mask, p, w, h):
        k = ok & mask
        keys = np.sort((100 * r[k].astype(np.int64) + src[k] * 10 + dst[k]) * 10**7 + t[k])
        ref = (100 * rr + p * 10 + w) * 10**7 + t0
        delta = np.r_[keys, 10**18][np.searchsorted(keys, ref + h, "right")] - ref
        return np.where(delta <= np.minimum(160, z["remaining"][s]), delta, 999)

    harm = (kind == 0) & (hp > 0)
    hit = first(harm, u, v, 32)
    back = first(harm, v, u, 32)
    late = first(harm, u, v, 64)
    kill = first(kind == 1, u, v, 32)
    np.testing.assert_array_equal(late < 999, a["y"][:, 5])
    np.testing.assert_array_equal(kill < 999, a["y"][:, 6])
    return hit, back, late, kill


def main():
    z = sample()
    with np.load(DUEL) as a, np.load(RAY) as r:
        np.testing.assert_array_equal(a["s"], r["s"])
        q, u, v = a["q"], a["u"], a["v"]
        hit, back, late, kill = times(z, a)
        seen = r["seen"]
        off = r["off"]
        look = seen[q, :, u, v]
        reply = seen[q, :, v, u]
        np.testing.assert_array_equal(look[:, 0], a["visible"])
        allies = (v[:, None] // 5 == np.arange(10) // 5) & (v[:, None] != np.arange(10))
        guard = (seen.transpose(0, 3, 1, 2)[q, u] & allies[:, None]).any(2)
        ally = (u[:, None] // 5 == np.arange(10) // 5) & (u[:, None] != np.arange(10))
        support = (seen.transpose(0, 3, 1, 2)[q, v] & ally[:, None]).any(2)
        theta = r["gaze"][q, :, u, v]
        line = r["line"][q, :, u, v]
        print(len(q), (hit < 999).sum(), (late < 999).sum(), look[:, 1:].any(1).sum())
        np.savez(
            FILE,
            s=a["s"],
            q=q,
            u=u,
            v=v,
            hit=hit,
            back=back,
            late=late,
            kill=kill,
            off=off,
            look=look,
            reply=reply,
            guard=guard,
            support=support,
            angle=theta,
            line=line,
            trade=a["y"][:, 7],
        )


if __name__ == "__main__":
    main()
