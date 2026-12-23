"""Distance-weighted demo emissions and listener motion toward fixed
bearings. These are not acoustic wave propagation or perception labels."""

import numpy as np
from crocoitefrontten16 import RAY, ROOT, at, build, degrees, development, events, fit, g, sample, torch

FILE = ROOT / "crocoitefronthear-cues-local.npz"


def inputs(z, a):
    s, q, w = a["s"], a["q"], a["w"]
    with np.load(RAY) as f:
        peer = f["peer"]
        has = f["has"]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    x = at(z, 32)[s]
    mid = at(z, 16)[s]
    start = at(z, 0)[s]
    early = mid.copy()
    early[:, :, 3:5] = start[:, :, 3:5]
    late = mid.copy()
    late[:, :, 3:5] = x[:, :, 3:5]
    current = degrees(late)
    past = degrees(mid)
    pre = degrees(early)
    vec = mid[:, None, :, :3] - mid[:, :, None, :3]
    dist = np.linalg.norm(vec, axis=3).clip(1)
    unit = vec / dist[:, :, :, None]
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    can = enemy & (mid[:, None, :, 5] > 0) & (mid[:, :, None, 5] > 0)
    weight = np.exp(-dist / 850) * can
    unseen = ~z["view"][s, 3:6].any(1)
    motion = ((x[:, :, :3] - mid[:, :, :3])[:, :, None] * unit).sum(3)
    toward = (past - current).clip(-60, 60)
    prior = (pre - past).clip(-60, 60)
    turn_gain = np.exp(-current / 15) - np.exp(-past / 15)

    def aggregate(name, mode):
        cnt = count(name, 0, 16, clock)
        if mode == "late":
            cnt = count(name, 16, 32, clock)
        if mode == "peer":
            cnt = np.where(has, cnt[np.arange(len(s))[:, None], peer], 0)
        active = weight * (cnt[:, None, :] > 0)
        if mode == "silent":
            active = weight
        response = prior if mode == "prior" else toward
        gain = np.exp(-past / 15) - np.exp(-pre / 15) if mode == "prior" else turn_gain
        close = ((mid[:, :, :3] - start[:, :, :3])[:, :, None] * unit).sum(3) if mode == "prior" else motion
        return np.c_[
            active.sum(2)[q, w],
            (active * unseen).max(2)[q, w],
            (active * response).sum(2)[q, w],
            (active * gain).sum(2)[q, w],
            (active * close).sum(2)[q, w],
            (active * unseen * response).sum(2)[q, w],
        ]

    def make(mode):
        return np.c_[aggregate("shot", mode) * (mode != "noshot"), aggregate("step", mode) * (mode != "nostep")].astype(
            "f"
        )

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = build(z)
    make = inputs(z, a)
    s = a["s"][a["q"]]
    bank = {k: a[k] for k in ("s", "q", "w", "y")}
    bank["signal"] = make("full")
    core = design("full")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "base", "silent", "peer", "prior", "late", "noshot", "nostep"):
            if split != "strict" and mode not in ("full", "base", "silent"):
                continue
            mat = np.c_[core, make(mode) * (mode != "base")]
            pred = np.mean([fit(mat, a["y"], tr[:, s], te[:, s], seed, True).sum(0) for seed in (628, 629)], 0)
            bank[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:2], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
