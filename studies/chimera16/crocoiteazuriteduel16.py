"""Predict unopposed contact, damage and trade routes for every live
opposing pair after the opening death. Inputs end at +32 ticks."""

import numpy as np
from crocoiteagatenet16 import contacts, fit, g, rotate, torch
from crocoiteazuriteray16 import FILE as LABEL
from crocoiteazuriteray16 import GRID, OUT, ROOT, degrees, development, sample
from crocoiteopalray16 import FILE as PEEK

FILE = ROOT / "crocoiteazuriteduel-local.npz"
NAMES = ["sight", "flank", "alone", "guard", "exchange", "hit", "kill", "trade", "surprise", "reply", "safe"]


def labels(z, a, q, u, v):
    s = a["s"][q]
    tick = z["t"][s]
    rr = z["r"][s].astype(np.int64)
    seen = a["seen"]
    watch = seen[q, u, v]
    unseen = watch & ~seen[q, v, u]
    ally = (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None])
    guard = (seen[q, :, u] & ally).any(1)
    isolated = unseen & ~guard
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    legal = (src >= 0) & (dst >= 0) & (gun == 1) & (src // 5 != dst // 5)

    def first(mask, actor, target, h):
        ok = legal & mask
        key = np.sort((100 * r[ok].astype(np.int64) + src[ok] * 10 + dst[ok]) * 10**7 + t[ok])
        ref = (100 * rr + actor * 10 + target) * 10**7 + tick
        return np.r_[key, 10**18][np.searchsorted(key, ref + h, "right")] - ref

    hurt = (kind == 0) & (hp > 0)
    end = np.minimum(z["remaining"][s], 160)
    hit = first(hurt, u, v, 64) <= end
    reply = first(hurt, v, u, 64) <= end
    death = first(kind == 1, u, v, 32)
    kill = death <= end
    ok = legal & (kind == 1)
    keys = np.sort((100 * r[ok].astype(np.int64) + dst[ok]) * 10**7 + t[ok])
    ref = (100 * rr + u) * 10**7 + tick
    lag = np.r_[keys, 10**18][np.searchsorted(keys, ref + np.minimum(death, 160), "right")] - ref
    trade = kill & (lag <= np.minimum(z["remaining"][s], death + 128))
    return np.c_[
        watch, unseen, isolated, watch & guard, hit | reply, hit, kill, trade, isolated & hit, reply, kill & ~trade
    ].astype("f")


def data(z):
    with np.load(LABEL) as a, np.load(PEEK) as r, np.load(GRID) as b:
        s = a["s"]
        np.testing.assert_array_equal(s, r["s"][b["ix"]])
        np.testing.assert_array_equal(s, b["s"])
        q, u, v = np.where(a["pair"])
        y = labels(z, a, q, u, v)
        rays = r["out"][b["ix"]]
        live = b["live"]
        cues = contacts(z, b)
    current = z["x"][s, 8]
    lines = z["view"][s, 7]
    veil = z["veil"][s, 7]
    view = lines & (degrees(current) <= 45) & (current[:, :, 14, None] <= 0)
    perm = rotate(live)
    allies = (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None])
    out = dict(s=s, q=q, u=u, v=v, y=y, visible=view[q, u, v], live=live)

    def role(k, l):
        base = current[q, k]
        cols = [
            base[:, 5:8],
            base[:, 8].clip(0, 30),
            base[:, 9:12],
            base[:, 14] > 0,
            k == z["p"][s[q]],
            lines[q, k, l],
            veil[q, k, l],
        ]
        for h in (4, 6, 8):
            x = z["x"][s, h]
            theta = degrees(x)[q, k, l]
            cols.extend(
                [
                    theta,
                    np.exp(-theta / 10),
                    z["view"][s[q], h - 1, k, l],
                    np.linalg.norm(x[q, k, :3] - x[q, l, :3], axis=1),
                ]
            )
        return np.column_stack(cols)

    state = np.c_[role(u, v), role(v, u), u < 5]
    cue = np.concatenate(cues, 2)

    def design(mode):
        which = 1 if mode == "reverse" else 0
        future = rays[:, :, :, which]
        if mode == "base":
            future = np.repeat(lines[:, :, :, None], 3, axis=3)
        who = perm[q, u] if mode == "wrong" else u
        link = future[q, :, who] & allies[:, :, None]
        ready = (degrees(current)[q, :, who] <= 45) & (current[q, :, 14] <= 0)
        support = np.c_[link.sum(1), (link & ready[:, :, None]).sum(1)]
        if mode == "solo":
            support *= 0
        own = cue[q, u].copy()
        rival = cue[q, v].copy()
        if mode == "mute":
            own *= 0
            rival *= 0
        if mode == "silent":
            own[:, [1, 2, 7, 8, 13, 14]] = 0
            rival[:, [1, 2, 7, 8, 13, 14]] = 0
        if mode == "stale":
            own[:, 12:] = own[:, 6:12]
            rival[:, 12:] = rival[:, 6:12]
        return np.c_[state, own, rival, future[q, u, v], future[q, v, u], support].astype("f")

    return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out, design = data(z)
    s = out["s"][out["q"]]
    print(out["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "solo", "wrong", "mute", "reverse", "silent", "stale"):
            if split != "strict" and mode not in ("full", "base", "solo", "mute"):
                continue
            x = design(mode)
            assert np.isfinite(x).all()
            out[split + "_" + mode] = fit(x, out["y"], tr[:, s], te[:, s], 599, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
