"""Use only earlier demo gun events to distinguish a shot inside a burst,
a recent burst ending, and no recent fire. These are proxies for readiness."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasejaspernet16 import DATA, OUT, RAY, SEEDS, SPLITS, compile_process, design, fit, predict, torch
from crocoitefeednet16 import k, sample

FILE = OUT / "crocoiteeuclasekyaniteburst-local.npz"
MODES = ("pad", "hist", "age", "burst", "stale", "wrong", "team", "target", "gun")


def clocks(stream, now):
    index = np.searchsorted(stream, now, "right")
    last = np.where(index >= 1, now - stream[index - 1], 10**8)
    prev = np.where(index >= 2, now - stream[index - 2], 10**8)
    gap = prev - last
    fresh = last < 40
    repeat = fresh & (gap >= 3) & (gap <= 12)
    n = index - np.searchsorted(stream, now - 40, "right")
    near = index - np.searchsorted(stream, now - 16, "right")
    rapid = repeat & (last < gap)
    return np.stack(
        [
            np.exp(-last / 6),
            np.exp(-last / 24),
            np.minimum(n, 6) / 6,
            np.minimum(near, 3) / 3,
            repeat,
            rapid,
            np.where(rapid, (gap - last) / 12, 0),
            fresh & ~repeat,
        ],
        -1,
    ).astype("f")


def options(b):
    z = sample()
    s = b["s"]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    stream = k.events()["shot"]
    c = clocks(stream, clock)
    stale = clocks(stream, clock - 40)
    i = np.arange(10)[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    perm = rotate(b["alive"])

    def pack(a):
        return np.concatenate([a[:, j], np.broadcast_to(a[:, i], a[:, j].shape)], -1)

    full = pack(c)
    hist = np.zeros_like(c)
    for r, (l, h) in enumerate([(6, 0), (16, 6), (40, 16)]):
        hist[..., r] = np.searchsorted(stream, clock - h, "right") > np.searchsorted(stream, clock - l, "right")
    age = c.copy()
    age[..., 4:] = 0
    team = c.reshape(-1, 2, 5, 8)
    live = b["alive"].reshape(-1, 2, 5, 1)
    total = (team * live).sum(2, keepdims=True)
    peers = (total - team) / (live.sum(2, keepdims=True) - 1).clip(min=1)
    return dict(
        pad=full * 0,
        hist=pack(hist),
        age=pack(age),
        burst=full,
        stale=pack(stale),
        wrong=pack(c[np.arange(len(s))[:, None], perm]),
        team=pack(peers.reshape(c.shape).astype("f")),
        target=full * (np.arange(16) >= 8),
        gun=full * (np.arange(16) < 8),
    )


def main():
    torch.use_deterministic_algorithms(True)
    call = compile_process()
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    base = b["x"]
    features = options(b)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            b["x"] = np.concatenate([base, features[mode]], -1)
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode + "_rate"] = v
            out[split + "_" + mode] = predict(call, v, b["alive"], b["killer"])
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
