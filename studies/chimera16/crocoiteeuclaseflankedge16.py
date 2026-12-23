"""Separate specific recent gun damage links from actor-level demo cues."""

import numpy as np
from crocoiteeuclaseflankdata16 import OUT
from crocoiteeuclaseflanknet16 import ROOT, experiment, sample
from crocoiteeuclaseflankteam16 import make

FILE = ROOT / "crocoiteeuclaseflankedge-local.npz"


def recent(z, b, hi):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    k = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 0) & (hp > 0)
    stream = np.sort((r[k].astype(np.int64) * 100 + src[k] * 10 + dst[k]) * 10**7 + t[k])
    s = b["s"]
    u = b["p"][:, None]
    v = b["v"]

    def pair(a, c):
        clock = (z["r"][s, None].astype(np.int64) * 100 + a * 10 + c) * 10**7 + z["t"][s, None] + hi
        return np.searchsorted(stream, clock, "right") > np.searchsorted(stream, clock - 16, "right")

    return np.stack([pair(v, u), pair(u, v)], 2)


def design(b):
    z = sample()
    base = make(b)
    rich = base["rich"]
    a = recent(z, b, 0)
    prev = recent(z, b, -16)

    def wrong(x):
        return np.take_along_axis(x, b["order"][:, :, None], axis=1)

    return dict(
        give=np.dstack([rich, a[:, :, 0]]),
        take=np.dstack([rich, a[:, :, 1]]),
        both=np.dstack([rich, a]),
        rotate=np.dstack([rich, wrong(a)]),
        old=np.dstack([rich, prev]),
        combined=np.dstack([base["hit"], a]),
        prior=np.dstack([base["hit"], a, prev]),
    )


if __name__ == "__main__":
    experiment(design, FILE)
