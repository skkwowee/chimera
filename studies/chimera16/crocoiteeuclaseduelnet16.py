"""Joint deaths across opposing players. Distinguish an immediate return
from two unrelated casualties, allowing third parties to enter the fight."""

import numpy as np
from crocoiteeuclasejointnet16 import FILE as NET
from crocoiteeuclasepathpair16 import FILE as PAIR
from crocoiteeuclasepathpair16 import (
    OUT,
    RAYS,
    ROOT,
    WALL,
    development,
    events,
    fit,
    g,
    rotate,
    sample,
    torch,
)

FILE = ROOT / "crocoiteeuclaseduelnet-local.npz"
NAMES = [
    "both",
    "return",
    "separate",
    "one",
    "contact",
    "a_dead",
    "b_dead",
    "a_kill",
    "b_kill",
    "a_else",
    "b_else",
    "a_hit",
    "b_hit",
    "a_trade",
    "b_trade",
    "early",
]


def data(z):
    with np.load(RAYS) as f, np.load(WALL) as w, np.load(PAIR) as p, np.load(NET) as b:
        s, q, j = f["s"], f["q"], f["j"]
        for k in ("q", "s", "j"):
            np.testing.assert_array_equal(f[k], b[k])
        x = f["now"]
        line = w["line"][:, :4]
        angle = w["angle"][:, :4]
        t, u, v = np.where(f["pair"] & (np.arange(10)[:, None] < 5))
        ids = np.flatnonzero(p["u"] < 5)
        for name, val in (("q", q[t]), ("j", j[t]), ("u", u), ("v", v)):
            np.testing.assert_array_equal(p[name][ids], val)
        raw = p["y"][ids]
        dead = np.zeros(x.shape[:2], bool)
        dead[b["k"], b["u"]] = b["dead"]
    r = z["r"][s[q]]
    clock = (100 * r[:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[q], None] + 32 * (1 + j[:, None])
    count = events(z)
    cues = np.stack([count(name, h - 16, h, clock) > 0 for name in ("shot", "step", "take") for h in (0, -16)], 2)
    with np.load(OUT / "popfire-local.npz") as b:
        rnd, stamp, src, dst, gun, kind, hp = b["events"].T
    kill = (kind == 1) & (dst >= 0)
    keys = np.sort((100 * rnd[kill].astype(np.int64) + dst[kill]) * 10**7 + stamp[kill])
    lag = np.r_[keys, 10**18][np.searchsorted(keys, clock, "right")] - clock
    np.testing.assert_array_equal((lag <= 64) & (x[:, :, 5] > 0), dead)
    a, b = dead[t, u], dead[t, v]
    both = a & b
    ab = raw[:, 6] > 0
    ba = raw[:, 7] > 0
    valid = kill & (gun == 1) & (src >= 0) & (src // 5 != dst // 5)
    shots = np.sort((100 * rnd[valid].astype(np.int64) + dst[valid]) * 10**7 + stamp[valid])
    fire = np.r_[shots, 10**18][np.searchsorted(shots, clock, "right")] - clock
    ta = ab & (fire[t, u] <= 64) & (lag[t, u] > lag[t, v])
    tb = ba & (fire[t, v] <= 64) & (lag[t, v] > lag[t, u])
    reply = both & (ta | tb)
    y = np.c_[
        both, reply, both & ~reply, a ^ b, raw[:, 0], a, b, ab, ba, a & ~ba, b & ~ab, raw[:, 3:5], ta, tb, raw[:, 1]
    ].astype("f")
    live = x[:, :, 5] > 0
    seen = line & (angle <= 45) & (x[:, None, :, 14, None] <= 0)
    aim = seen * np.exp(-angle / 14)
    perm = rotate(live)
    gap = np.linalg.norm(x[t, u, :3] - x[t, v, :3], axis=1)

    def design(mode):
        cols = [np.log1p(gap), np.exp(-gap / 600), j[t]]
        for who, target in ((u, v), (v, u)):
            now = x[t, who]
            signal = cues[t, who]
            cols.extend(
                [
                    now[:, 5],
                    now[:, 6],
                    now[:, 7],
                    now[:, 8].clip(0, 30),
                    now[:, 9],
                    now[:, 10],
                    now[:, 11],
                    now[:, 14] > 0,
                ]
            )
            cols.extend((signal * 0 if mode == "mute" else signal).T)
            for k in range(4):
                h = 0 if mode == "freeze" else k
                other = perm[t, target] if mode == "wrong" else target
                view = seen[t, h, who, target]
                angle_hit = aim[t, h, who, target]
                allies = seen[:, h].sum(1)[t, other] - seen[t, h, who, other]
                focus = aim[:, h].sum(1)[t, other] - aim[t, h, who, other]
                if mode == "solo":
                    allies *= 0
                    focus *= 0
                cols.extend([view, angle_hit, line[t, h, who, target], angle[t, h, who, target], allies, focus])
        return np.column_stack(cols).astype("f")

    return dict(s=s, q=q, j=j, t=t, u=u, v=v, y=y, lag=lag), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    i = a["s"][a["q"][a["t"]]]
    xx = {k: make(k) for k in ("full", "solo", "wrong", "freeze", "mute")}
    print(len(i), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"]), ("repeat", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 1:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 1123 if mode == "repeat" else 1117, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
