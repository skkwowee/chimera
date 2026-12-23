"""Live landmark at +32. Use present geometry and motion versus
the intervening trajectory. Future trade requires a distinct later tick."""

import numpy as np
from crocoitebreaknet16 import FILE as BANK
from crocoitebreaknet16 import RAYS, ROOT, at, degrees, development, events, fit, g, sample, torch
from crocoiteonairpair16 import OUT

FILE = ROOT / "crocoitebreakland-live-local.npz"
NAMES = [
    "win",
    "view48",
    "view64",
    "gone64",
    "give",
    "take",
    "dead",
    "kill",
    "reply",
    "fire",
    "traded",
    "trade",
    "ally",
    "threat",
]


def returns(z, s, v, p):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, i, j, gun, kind, _ = f["events"].T
    ok = (kind == 1) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    keys = (100 * r[ok].astype(np.int64) + j[ok]) * 10**7 + t[ok]
    order = np.argsort(keys)
    who = np.r_[i[ok][order], -1]
    keys = np.r_[keys[order], 10**18]
    base = 100 * z["r"][s].astype(np.int64)
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    idx = np.arange(len(v))
    clock = (base[:, None] + np.arange(10)) * 10**7 + z["t"][s, None]
    pos = np.searchsorted(keys, clock + 32, "right")
    lag = keys[pos] - clock
    killer = who[pos]
    valid = lag <= end[:, None]
    back = lag[idx[:, None], killer.clip(0, 9)]
    trades = valid & (back > lag) & (back <= end[:, None])
    partner = (np.arange(10) // 5 == v[:, None] // 5) & (np.arange(10) != v[:, None])
    return np.c_[
        trades[idx, v],
        (trades & (who[pos[idx[:, None], killer.clip(0, 9)]] == v[:, None])).any(1),
        valid[idx, p] & (killer[idx, p] != v),
        (valid & partner & (killer == p[:, None])).any(1),
    ]


def make(z, d):
    with np.load(BANK) as f, np.load(RAYS) as b:
        q = np.flatnonzero(f["ok"])
        s, p, v, hit, pre, y, shooter = [f[k][q] for k in ("s", "p", "v", "hit", "pre", "y", "shooter")]
        status = b["status"][q // 2]
        ray = b["out"][q // 2, :, q % 2, 0]
    np.testing.assert_array_equal(s[::2], s[1::2])
    win = d.win.to_numpy()[z["r"][s]] == (v < 5)
    labels = np.c_[win, ray[:, 4:6], np.isin(status[:, 5], [1, 2, 3]), y[:, 10:16], returns(z, s, v, p)].astype("f")
    count = events(z)

    def key(k):
        return (100 * z["r"][s].astype(np.int64) + k) * 10**7 + z["t"][s]

    def frame(t):
        x = at(z, t)[s]
        a = degrees(x)
        r = np.arange(len(x))
        h = np.searchsorted(z["hs"], t)
        line = z["view"][s, h]
        aim = line * np.exp(-a / 10) * (x[:, :, 14, None] <= 0)
        dist = np.linalg.norm(x[r, p, :3] - x[r, v, :3], axis=1)

        def side(k, l):
            team = np.arange(10) // 5 == k[:, None] // 5
            live = team & (x[:, :, 5] > 0)
            gap = np.linalg.norm(x[:, :, :3] - x[r, k, None, :3], axis=2)
            others = live & (np.arange(10) != k[:, None])
            return np.c_[
                x[r, k, 5:9],
                x[r, k, 11],
                x[r, k, 14] > 0,
                a[r, k, l],
                aim[r, k, l],
                line[r, k, l],
                line[r, :, k].sum(1),
                z["veil"][s, h, :, k].sum(1),
                live.sum(1),
                (x[:, :, 5] * live).sum(1),
                (x[:, :, 7] * live).sum(1),
                (others * np.exp(-gap / 500)).max(1),
                (others * aim[r, :, l]).max(1),
                (others * aim.max(2)).sum(1),
                (others * aim.max(1)).sum(1),
            ]

        def pace(k, l):
            shift = x[r, k, :3] - at(z, t - 8)[s, k, :3]
            delta = x[r, l, :3] - x[r, k, :3]
            return np.c_[np.linalg.norm(shift, axis=1), (shift * delta).sum(1) / dist.clip(1)]

        def cues(names):
            return np.column_stack([count(name, t - 8, t, key(k)) for name in names for k in (v, p)])

        return (
            np.c_[dist, side(v, p), side(p, v)],
            np.c_[pace(v, p), pace(p, v)],
            cues(["give", "take"]),
            cues(["step", "shot"]),
        )

    now, speed, damage, audio = frame(32)
    current = np.c_[shooter, v < 5, (z["t"][s] - z["start"][s]) / 64, now, speed, damage, audio]
    frames = [frame(t) for t in (8, 16, 24)]
    hist = [np.stack(block, 1) for block in zip(*frames, strict=True)]

    def design(mode):
        parts = [current]
        for j, block in enumerate(hist):
            if mode == "reverse":
                block = block[:, ::-1]
            if mode == "swap":
                block = block[np.arange(len(s)) ^ 1]
            if (
                mode in ("now", "direct")
                or (mode == "motion" and j != 1)
                or (mode == "noaudio" and j == 3)
                or (mode == "nocue" and j >= 2)
            ):
                block = np.zeros_like(block)
            parts.append(block.reshape(len(s), -1))
        x = np.column_stack(parts).astype("f")
        assert np.isfinite(x).all()
        return x

    return dict(q=q, s=s, p=p, v=v, y=labels, shooter=shooter, hit=hit, pre=pre, path=y[:, :8]), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = make(z, d)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "now", "motion", "reverse", "swap", "noaudio", "nocue", "direct", "solo"):
            if split != "strict" and mode in ("reverse", "swap", "nocue", "motion"):
                continue
            x = design(mode)
            y = a["y"] if mode not in ("direct", "solo") else a["y"][:, :1]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (214, 215)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
