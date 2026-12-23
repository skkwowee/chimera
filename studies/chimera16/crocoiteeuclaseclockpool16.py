"""Train first incoming fire on all targets. Mask the exposed player only
at inference. Renormalizing is a modeling assumption, tested separately."""

import numpy as np
from crocoiteeuclaseclocknet16 import GRID, KIT, PAIRS, ROOT, SEEDS, development, expanded, fit, g, sample, torch
from crocoiteeuclaseexitgrid16 import OUT, RAW, RAY, events
from crocoiteeuclaseonsetgun16 import design
from crocoitephenakiteroll16 import degrees

FILE = ROOT / "crocoiteeuclaseclockpool-local.npz"
MODES = ("pool", "history", "mute", "still", "back", "simple")


def labels(z, b):
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, tick, src, dst, gun, kind, hp = f["events"].T
    i = b["s"][b["q"]]
    ref = (
        (100 * z["r"][i, None].astype(np.int64) + 10 * b["v"] + b["u"][:, None]) * 10**7
        + z["t"][i, None]
        + 32 * (1 + b["j"][:, None])
    )
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def lag(mask):
        k = legal & mask
        seq = np.sort((rnd[k].astype(np.int64) * 100 + 10 * src[k] + dst[k]) * 10**7 + tick[k])
        return np.where(b["live"], (np.r_[seq, 10**18][np.searchsorted(seq, ref, "right")] - ref).clip(max=256), 256)

    hit = lag(((kind == 0) & (hp > 0)) | (kind == 1))
    kill = lag(kind == 1)
    np.testing.assert_array_equal(hit <= 64, b["pair"][:, :, 4])
    np.testing.assert_array_equal(kill <= 64, b["pair"][:, :, 7])
    return hit, kill


def times(lag):
    credit = (lag == lag.min(1, keepdims=True)) & (lag <= 64)
    rate = credit / credit.sum(1, keepdims=True).clip(1)
    return np.stack([rate * (lag <= 32), rate * (lag > 32)], 2).astype("f")


def history(z, b):
    t, u, v = b["t"], b["u"], b["v"]
    first = np.unique(t, return_index=True)[1]
    q, j = b["q"][first], b["j"][first]
    i = b["s"][q]
    with np.load(RAW) as raw, np.load(RAY) as ray:
        np.testing.assert_array_equal(b["s"], raw["s"])
        now = raw["x"][q, 4 * j]
        old = raw["x"][q, np.maximum(4 * j - 1, 0)]
        old[j == 0] = z["x"][i[j == 0], 7]
        prev = degrees(old)
        current = degrees(now)
        seen = ray["seen"][q, np.maximum(4 * j - 1, 0)]
        seen[j == 0] = False
    clock = (100 * z["r"][i, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][i, None] + 32 * (1 + j[:, None])
    count = events(z)
    sound = np.stack([count(k, h - 8, h, clock) > 0 for k in ("shot", "step", "take") for h in (0, -8, -16)], 2)
    cols = []
    r = t[:, None]
    for a, c in ((v, u[:, None]), (u[:, None], v)):
        pre, post = prev[r, a, c], current[r, a, c]
        strength = np.exp(-post / 12)
        delta = (pre - post).clip(-25, 25) / 25
        # Associate the candidate's turn with the other player's demo events.
        cols.extend([np.exp(-pre / 12), delta, strength * delta, seen[r, a, c], np.exp(-post / 3)])
        cues = sound[r, c]
        distance = np.linalg.norm(now[r, a, :3] - now[r, c, :3], axis=2)
        for k in range(3):
            fresh = cues[:, :, 3 * k]
            earlier = cues[:, :, 3 * k + 1 : 3 * k + 3].any(2)
            cols.extend([fresh * np.exp(-distance / 1200), earlier * np.exp(-distance / 1200), earlier * delta])
    return 2 * np.stack(cols, 2).astype("f")


def variants(x, h, ok, mode):
    v = x.copy()
    w = h.copy()
    if mode in ("pool", "simple"):
        w *= 0
    if mode == "back":
        for start in (0, 14):
            w[:, :, start + 1 : start + 3] *= -1
            for k in (7, 10, 13):
                w[:, :, start + k] *= -1
    for start in (0, 41):
        if mode == "mute":
            v[:, :, start + np.array([11, 12, 14, 15])] = 0
            offset = 0 if start == 0 else 14
            w[:, :, offset + 5 : offset + 14] = 0
        if mode == "still":
            v[:, :, start + 23 : start + 41] = np.tile(v[:, :, start + 17 : start + 23], (1, 1, 3))
    y = np.concatenate([v, w], 2)
    y[~ok] = 0
    assert np.isfinite(y).all()
    return expanded(y)


def data():
    z = sample()
    with np.load(GRID) as b, np.load(PAIRS) as a, np.load(KIT) as kit:
        i = b["s"][b["q"]]
        lookup = np.full((max(b["t"]) + 1, 10), -1)
        lookup[b["t"], b["u"]] = np.arange(len(i))
        ids = lookup[a["r"], a["rival"]]
        assert np.all(ids >= 0)
        np.testing.assert_array_equal(b["v"][ids], a["mate"])
        hit, kill = labels(z, b)
        ok = b["live"]
        aid = a["aid"]
        np.testing.assert_array_equal(np.where(aid, hit[ids], 256), a["hit_ally"])
        x = design(b, kit, "combined")
        h = history(z, b)
        y = np.stack([times(hit), times(kill)], 3).reshape(len(i), 10, 2)
    return z, i, ids, ok, aid, x, h, y


def main():
    torch.use_deterministic_algorithms(True)
    z, i, ids, ok, aid, x, h, y = data()
    out = {}
    d = development()[0]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in MODES:
            xx = variants(x, h, ok, mode)
            lab = y.copy()
            if mode == "simple":
                lab[:, :, 1] = 0
            pp = []
            for seed in SEEDS:
                logits = fit(xx, lab, ok.repeat(2, 1), tr[:, i], te[:, i], seed)
                odds = np.exp(logits[ids].astype(float).reshape(len(ids), 5, 2, 2))
                masked = odds * aid[:, :, None, None]
                p = masked / (1 + masked.sum((1, 2), keepdims=True))
                other = masked / (1 + odds.sum((1, 2), keepdims=True))
                pp.append(np.concatenate([p, other], 3))
            out[split + "_" + mode] = np.mean(pp, axis=0).astype("f")
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
