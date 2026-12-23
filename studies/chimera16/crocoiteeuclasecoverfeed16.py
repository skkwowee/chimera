"""After a gun death, which living teammate can immediately return it?
Represent shooter identity from the kill feed, use spectator states sampled
strictly before that death. Each victim appears once per round."""

import numpy as np
from crocoiteeuclasecoverlabel16 import FILE as LABEL
from crocoiteeuclasecoverlabel16 import OUT, ROOT, sample
from crocoitephenakiteroll16 import RAW, RAY, development, events, fit, g, rotate, torch

FILE = ROOT / "crocoiteeuclasecoverfeed-local.npz"
NAMES = ["return", "damage", "quick", "first", "alive"]


def build(z):
    with np.load(LABEL) as a:
        k = np.flatnonzero(a["y"][:, 0] > 0)
        ix = k[np.unique(a["q"][k] * 10 + a["u"][k], return_index=True)[1]]
        q, u, s = a["q"][ix], a["u"][ix], a["s"]
        v = a["killer"][ix]
        y = a["y"][ix]
        off = 32 * (a["j"][ix] + 1) + a["death_lag"][ix]
        stop = a["stop"][ix]
        reply = a["reply"][ix]
    h = (off - 33) // 8
    assert np.all((32 + 8 * h < off) & (32 + 8 * h >= off - 8))
    i = s[q]
    r = z["r"][i]
    tick = z["t"][i] + off
    with np.load(RAW) as b, np.load(RAY) as c, np.load(OUT / "popfire-local.npz") as f:
        x = b["x"][q, h]
        seen = c["seen"][q, h]
        ray = c["line"][q, h]
        angle = c["gaze"][q, h]
        rnd, t, src, dst, gun, kind, hp = f["events"].T
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def lookup(mask, code, ref):
        keys = np.sort((100 * rnd[mask].astype(np.int64) + code[mask]) * 10**7 + t[mask])
        return np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref

    base = (100 * r.astype(np.int64)[:, None] + np.arange(10)) * 10**7 + tick[:, None]
    lag = lookup((kind == 1) & (dst >= 0), dst, base)
    live = x[:, :, 5] > 0
    mates = (np.arange(10) // 5 == u[:, None] // 5) & (np.arange(10) != u[:, None]) & live
    row, w = np.where(mates)
    target = v[row]
    ref = (100 * r[row].astype(np.int64) + w * 10 + target) * 10**7 + tick[row]
    kill = lookup(legal & (kind == 1), src * 10 + dst, ref)
    hit = lookup(legal & (((kind == 0) & (hp > 0)) | (kind == 1)), src * 10 + dst, ref)
    back = lookup(legal & (((kind == 0) & (hp > 0)) | (kind == 1)), src * 10 + dst, ref + (target - w) * 9 * 10**7)
    returned = kill <= stop[row]
    damage = hit <= stop[row]
    labels = np.c_[returned, damage, returned & (kill <= 32), damage & (hit < back), lag[row, w] > stop[row]].astype(
        "f"
    )
    np.testing.assert_array_equal(np.bincount(row, weights=returned, minlength=len(q)), y[:, 1])
    np.testing.assert_array_equal(np.bincount(row, weights=damage, minlength=len(q)) > 0, y[:, 3])
    np.testing.assert_array_equal((seen[np.arange(len(q)), :, v] & mates).any(1), y[:, 4])
    count = events(z)
    history = np.stack([count(name, -32, 0, base - 1) > 0 for name in ("step", "shot", "take")], 2)
    perm = rotate(live)

    def design(mode):
        attacker = perm[row, target] if mode == "wrong" else target
        person = perm[row, w] if mode == "substitute" else w
        ally = x[row, person]
        victim = x[row, u[row]]
        foe = x[row, attacker]
        gap = np.linalg.norm(ally[:, :3] - victim[:, :3], axis=1)
        near = np.linalg.norm(ally[:, :3] - foe[:, :3], axis=1)
        dist = np.linalg.norm(foe[:, :3] - victim[:, :3], axis=1)
        state = np.c_[
            gap,
            np.exp(-gap / 400),
            ally[:, 5:8],
            ally[:, 8].clip(0, 30),
            ally[:, 9:12],
            ally[:, 14] > 0,
            mates.sum(1)[row],
            w < 5,
        ]
        context = np.c_[near, np.exp(-near / 500), dist, foe[:, 5:8], foe[:, 14] > 0]
        sight = []
        for left, right in ((person, attacker), (attacker, person)):
            aim = angle[row, left, right]
            sight.extend(
                [
                    seen[row, left, right],
                    ray[row, left, right],
                    aim,
                    np.exp(-aim / 12),
                    np.exp(-aim / 12) * ray[row, left, right],
                ]
            )
        line = np.column_stack(sight)
        cues = np.c_[history[row, person], history[row, attacker]]
        if mode in ("distance", "local"):
            line *= 0
        if mode == "local":
            context *= 0
        if mode in ("local", "mute"):
            cues[:] = False
        return np.c_[state, context, line, cues].astype("f")

    return dict(
        s=s,
        q=q,
        v=v,
        u=u,
        w=w,
        row=row,
        h=h,
        off=off,
        y=labels,
        actual=y,
        reply=reply,
        stop=stop,
        hit=hit,
        kill=kill,
        seen=seen[row, w, target],
    ), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    i = a["s"][a["q"][a["row"]]]
    xx = {k: make(k) for k in ("full", "distance", "local", "wrong", "mute", "substitute")}
    print(len(i), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 1:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 1021, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
