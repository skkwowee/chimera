"""Ordered living opponents. Predict exact gun contact and conversion."""

import numpy as np
from crocoiteeuclasepathcast16 import RAYS, ROOT, WALL, development, fit, g, sample, torch
from crocoiteeuclasepathexchange16 import OUT
from crocoitephenakiteroll16 import events, rotate

FILE = ROOT / "crocoiteeuclasepathpair-local.npz"
NAMES = ["contact", "early", "late", "give", "take", "first", "kill", "die", "safe", "trade"]


def labels(z, r, clock, u, v):
    with np.load(OUT / "popfire-local.npz") as b:
        rnd, t, src, dst, gun, kind, hp = b["events"].T
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def lag(mask, a, b, reply=False, after=0):
        k = mask & legal
        actor = dst[k] if reply else src[k] * 10 + dst[k]
        which = a if reply else a * 10 + b
        keys = np.sort((rnd[k].astype(np.int64) * 100 + actor) * 10**7 + t[k])
        ref = (r.astype(np.int64) * 100 + which) * 10**7 + clock
        return np.r_[keys, 10**18][np.searchsorted(keys, ref + after, "right")] - ref

    hit = ((kind == 0) & (hp > 0)) | (kind == 1)
    give = lag(hit, u, v)
    take = lag(hit, v, u)
    kill = lag(kind == 1, u, v)
    die = lag(kind == 1, v, u)
    ret = lag(kind == 1, u, v, True, kill.clip(max=64))
    first = np.minimum(give, take)
    traded = (kill <= 64) & (ret <= kill + 128)
    return np.c_[
        first <= 64,
        first <= 32,
        (first > 32) & (first <= 64),
        give <= 64,
        take <= 64,
        (give < take) & (give <= 64),
        kill <= 64,
        die <= 64,
        (kill <= 64) & ~traded,
        traded,
    ].astype("f")


def build(z):
    with np.load(RAYS) as f, np.load(WALL) as w:
        s, q, j = f["s"], f["q"], f["j"]
        for k in ("s", "q", "j"):
            np.testing.assert_array_equal(f[k], w[k])
        x = f["now"]
        line = w["line"]
        gaze = w["angle"]
        t, u, v = np.where(f["pair"])
        back = f["line"][:, 6]
    r = z["r"][s[q]]
    tick = z["t"][s[q]] + 32 * (j + 1)
    y = labels(z, r[t], tick[t], u, v)
    d = np.linalg.norm(x[t, u, :3] - x[t, v, :3], axis=1)
    ready = x[:, :, 14] <= 0
    seen = line & (gaze <= 45) & ready[:, None, :, None]
    count = events(z)
    clock = (100 * r[:, None].astype(np.int64) + np.arange(10)) * 10**7 + tick[:, None]
    cues = np.stack([count(k, h - 16, h, clock) > 0 for k in ("step", "shot", "take") for h in (0, -16)], 2)
    perm = rotate(x[:, :, 5] > 0)

    def design(mode):
        cols = [np.log1p(d), np.exp(-d / 700), j[t], u < 5]
        for a, b in ((u, v), (v, u)):
            now = x[t, a]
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
                    a == z["p"][s[q[t]]],
                ]
            )
            h = cues[t, a]
            cols.extend((h * 0 if mode == "mute" else h).T)
            for k in (0, 1, 2, 3):
                i = 0 if mode == "freeze" else k + 3 if mode == "quick" and k else k
                actor = perm[t, a] if mode == "wrong" and k else a
                target = perm[t, b] if mode == "wrong" and k else b
                l = line[t, i, actor, target]
                angle = gaze[t, i, actor, target]
                support = seen[:, i].sum(1)[t, target] - seen[t, i, actor, target]
                if k and mode == "back":
                    l = back[t, a, b]
                    angle = gaze[t, 0, a, b]
                    support = support * 0
                cols.extend(
                    [l, angle, np.exp(-angle / 10), l * np.exp(-angle / 10), support if mode != "solo" else support * 0]
                )
        return np.column_stack(cols).astype("f")

    return dict(s=s, q=q[t], j=j[t], u=u, v=v, y=y, blind=~seen[t, 0, u, v] & ~seen[t, 0, v, u]), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    i = a["s"][a["q"]]
    print(len(i), a["y"].sum(0), flush=True)
    xx = {k: make(k) for k in ("full", "quick", "freeze", "wrong", "back", "mute", "solo")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 1:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 991, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
