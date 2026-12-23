"""One-second deaths, returns on the same killer, and simultaneous cover.
Forecasts never consume future identity or availability."""

import numpy as np
from crocoiteeuclasepathexchange16 import FILE as ACTOR
from crocoiteeuclasepathexchange16 import OUT, ROOT, sample
from crocoitephenakiteroll16 import RAY

FILE = ROOT / "crocoiteeuclasecoverlabel-local.npz"
NAMES = [
    "dead",
    "returned",
    "unanswered",
    "reply_damage",
    "supported",
    "cross",
    "caught",
    "exposed",
    "double",
    "escape",
    "trade",
    "secure",
    "give",
    "contact",
    "wounded",
    "new",
]


def main():
    z = sample()
    with np.load(ACTOR) as b, np.load(OUT / "popfire-local.npz") as f, np.load(RAY) as c:
        a = {k: b[k] for k in ("q", "j", "s", "u", "blind", "lag")}
        q, j, s, u = a["q"], a["j"], a["s"], a["u"]
        rnd, t, src, dst, gun, kind, hp = f["events"].T
        y = b["y"]
        seen = c["seen"]
    i = s[q]
    ref = (100 * z["r"][i].astype(np.int64) + u) * 10**7 + z["t"][i] + 32 * (j + 1)
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def next_event(mask, actor, clock):
        idx = np.flatnonzero(mask & legal)
        keys = (100 * rnd[idx].astype(np.int64) + actor[idx]) * 10**7 + t[idx]
        order = np.argsort(keys)
        pos = np.searchsorted(keys[order], clock, "right")
        return np.r_[keys[order], 10**18][pos] - clock, np.r_[idx[order], -1][pos]

    lag, ix = next_event(kind == 1, dst, ref)
    dead = lag <= 64
    killer = np.where(dead, src[ix], 0).astype(int)
    clock = ref - u * 10**7 + killer * 10**7 + lag.clip(max=64)
    reply, who = next_event(kind == 1, dst, clock)
    damage, _ = next_event(((kind == 0) & (hp > 0)) | (kind == 1), dst, clock)
    stop = np.minimum(128, z["remaining"][i] - 32 * (j + 1) - lag.clip(max=64))
    returned = dead & (reply <= stop)
    hurt = dead & (damage <= stop)
    assert np.all(src[who[returned]] // 5 == u[returned] // 5)
    assert np.all(src[who[returned]] != u[returned])
    r = np.arange(len(q))
    h = 4 * j
    # Last sampled frame strictly preceding actor death.
    pre = h + (lag.clip(max=64) - 1) // 8
    eye = seen[q, pre, :, killer]
    support = dead & ((eye.sum(1) - eye[r, u]) > 0)
    x = seen[q[:, None], h[:, None] + np.arange(1, 9)]
    watch = x[r, :, u]
    threat = x.transpose(0, 1, 3, 2)[r, :, u]
    help_count = x.sum(2) - watch
    cross = (watch & (help_count > 0)).any((1, 2))
    caught = (threat & (help_count == 0)).any((1, 2))
    exposed = threat.any((1, 2))
    double = (threat.sum(2) > 1).any(1)
    escape = exposed & ~(y[:, 1] > 0) & ~threat[:, -1].any(1)
    labels = np.c_[
        dead,
        returned,
        dead & ~returned,
        hurt,
        support,
        cross,
        caught,
        exposed,
        double,
        escape,
        y[:, [4, 3, 8, 9]],
        y[:, 2] > 0,
        y[:, 13],
    ].astype("f")
    print(labels.sum(0), np.sum(dead != y[:, 1]), np.sum(dead & (reply <= 128) & ~returned), flush=True)
    np.savez(FILE, **a, y=labels, death_lag=lag, killer=killer, reply=reply, stop=stop)


if __name__ == "__main__":
    main()
