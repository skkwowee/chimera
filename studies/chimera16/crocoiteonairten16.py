"""All-player updates at a fresh five-on-five shot and 32 ticks later.
Clock zero is the demo tick of the shot, including simultaneous damage.
Forecast remaining casualties up to tick 128, with a fixed deadline."""

import numpy as np
from crocoiteflashten16 import ROOT, degrees, fit, g, k, m, torch
from crocoiteonairpair16 import at, development, events, sample

FILE = ROOT / "crocoiteonairten-risk-local.npz"
NAMES = ["dead", "kill", "take", "give", "quick", "shot", "trade"]


def board(z):
    count = events(z)
    active = (at(z, -1)[:, :, 5] > 0).all(1) & (at(z, 0)[:, :, 5] > 0).all(1)
    # One onset per 5 second bin. Original time and slot order break ties.
    valid = np.flatnonzero(active)
    ix = valid[np.unique(z["r"][valid] * 10000 + (z["t"][valid] - z["start"][valid]) // 320, return_index=True)[1]]
    ix.sort()
    live = at(z, 32)[ix, :, 5] > 0
    expected = count("dead", 0, 32)[ix] == 0
    later = (
        (z["remaining"][ix] >= 32)
        & (z["t"][ix] + 32 < z["plant"][ix])
        & live[:, :5].any(1)
        & live[:, 5:].any(1)
        & (live == expected).all(1)
    )
    s = np.repeat(ix, 2)
    h = np.tile([0, 32], len(ix))
    keep = (h == 0) | np.repeat(later, 2)
    s, h = s[keep], h[keep]
    j = np.searchsorted(z["hs"], h)
    rays = np.stack([z["view"][s, j], z["veil"][s, j]], 3)
    a = z["x"][s, np.searchsorted(z["off"], h)]
    return s, h, a, a[:, :, 5] > 0, rays


def prepare(z):
    s, h, a, live, rays = board(z)
    q, u = np.where(live)
    slot = np.arange(10)
    enemy = slot[:, None] // 5 != slot // 5
    team = ~enemy & ~np.eye(10, dtype=bool)
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None] + h[:, None]
    log = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, t, src, dst, gun, kind, _ = f["events"].T
    step = (kind == 3) & (src >= 0)
    log["step"] = np.sort((100 * rr[step].astype(np.int64) + src[step]) * 10**7 + t[step])

    def count(name, lo, hi):
        v = log[name]
        return np.searchsorted(v, clock + hi, "right") - np.searchsorted(v, clock + lo, "right")

    end = np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1) - h
    assert (end >= 0).all()

    def outcome(name, duration):
        return count(name, 0, np.minimum(end[:, None], (duration - h[:, None]) if duration == 128 else duration)) > 0

    # Mark a gun kill of an opponent who killed a teammate in the
    # previous two seconds, including kills before this update.
    kill = (kind == 1) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    base = 100 * rr[kill].astype(np.int64)
    keys = (base + src[kill]) * 10**7 + t[kill]
    other = (base + dst[kill]) * 10**7 + t[kill]
    times = np.sort(keys)
    trade = np.searchsorted(times, other) > np.searchsorted(times, other - 128)
    log["trade"] = np.sort(keys[trade])
    y = np.column_stack(
        [
            outcome(name, dur)[q, u]
            for name, dur in zip(
                ("dead", "kill", "take", "give", "dead", "shot", "trade"),
                (128, 128, 128, 128, 32, 32, 128),
                strict=True,
            )
        ]
    ).astype("f")
    before = z["x"][s, np.searchsorted(z["off"], h - 8)]
    dist = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
    close = np.exp(-dist / 650) * live[:, None, :]
    pose = np.exp(-degrees(a) / 12)
    line = rays[:, :, :, 0] & enemy
    aim = line * pose * (a[:, :, 14, None] <= 0)
    inbound = aim.transpose(0, 2, 1)
    last = np.exp(-degrees(before) / 12)

    def group(*cols):
        return np.column_stack([v[q, u] for v in cols]).astype("f")

    def role(i):
        return slot == z[i][s, None]

    base = np.c_[
        u < 5,
        h[q],
        a[q, u, 5:8],
        a[q, u, 8].clip(0, 30),
        a[q, u, 14] > 0,
        role("i")[q, u],
        (slot[None, :] // 5 == z["i"][s, None] // 5)[q, u],
        (close * enemy).max(2)[q, u],
        (close * team).max(2)[q, u],
    ].astype("f")
    sight = group(
        line.sum(2),
        line.sum(1),
        aim.max(2),
        inbound.max(2),
        (rays[:, :, :, 1] & enemy).sum(2),
        (close * line).max(2),
        (pose * enemy * live[:, None, :]).max(2),
    )
    movement = group(
        np.linalg.norm(a[:, :, :3] - before[:, :, :3], axis=2),
        ((pose - last) * line).max(2),
        ((pose - last) * line).max(1),
    )
    # Different teammate can cover the same enemy or aim at a player threatening me.
    support = aim.sum(1)[:, None, :] - aim
    cover = group(
        (inbound * support).max(2),
        (aim * support).max(2),
        (aim * (inbound.sum(1)[:, None, :] - inbound)).max(2),
        (close * team).sum(2),
        (close * enemy).sum(2),
        (inbound * (1 - aim)).max(2),
    )

    def cues(name):
        cur = count(name, -8, 0)
        old = count(name, -16, -8)
        emit = cur[:, None, :] > 0
        energy = np.exp(-dist / (800 if name == "step" else 1600)) * emit
        return group(
            cur,
            old,
            (energy * team).sum(2),
            (energy * enemy).sum(2),
            (energy * enemy * ~line).sum(2),
            (aim * emit).max(2),
            (inbound * emit).max(2),
        )

    blocks = dict(view=sight, move=movement, cover=cover, shot=cues("shot"), step=cues("step"), damage=cues("take"))
    _, first, idx, n = np.unique(q * 2 + u // 5, return_index=True, return_inverse=True, return_counts=True)
    peer = first[idx] + (np.arange(len(q)) - first[idx] + 1) % n[idx]

    def arm(mode):
        out = [base]
        for name, v in blocks.items():
            if mode == "peer":
                v = v[peer]
            if mode == "wrong" and name in ("shot", "step", "damage"):
                v = v[peer]
            if (
                mode == name
                or mode == "base"
                or (mode == "mute" and name in ("shot", "step"))
                or (mode == "simple" and name != "view")
            ):
                v = v * 0
            out.append(v)
        return np.column_stack(out)

    return dict(s=s, h=h, q=q, u=u, y=y), arm


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    a, arm = prepare(z)
    q = a["q"]
    s = a["s"][q]
    print(len(q), a["y"].mean(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "simple", "peer", "mute", "direct"):
            if split != "strict" and mode in ("direct", "mute"):
                continue
            x = arm(mode)
            y = a["y"] if mode != "direct" else a["y"][:, :1]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed).sum(0) for seed in (671, 672)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
