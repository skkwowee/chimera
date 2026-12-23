"""Early actor controls and subsequent alignment changes."""

import numpy as np
from crocoiteeuclasebowrelay16 import ALLOW, ROLE, SPLITS, TIME, G, V, arc, base, gpu, load, order, path, prior, solve
from crocoiteeuclasezephyrscore16 import OUT


def store(tag):
    return OUT / ("crocoiteeuclasecord" + tag + "-local.npz")


from crocoiteeuclasejaspercue16 import rotate

SHARE = {"rotated": 0.5, "wrongshot": 0.5, "turn": 0.5, "wrongturn": 0.5, "hold": 0.5}


def features(f, bank, key):
    x = base(f, bank, "early")
    # Get the alive mask from legal pairs. Rows with no opponent cannot generate a duel.
    mask = f["mask"].reshape(-1, 10, 5)
    live = mask.any(2)
    perm = rotate(live)
    row = np.arange(len(x))[:, None]
    fake = perm[:, V] * 5 + perm[:, G] % 5
    flags = x[:, :, -8:]
    if key in ("rotated", "wrongshot"):
        flags = flags[row, fake]
        if key == "wrongshot":
            flags = flags[:, :, 2:4]
        return np.dstack([x[:, :, :-8], flags])
    if key == "wrongturn":
        flags = flags[row, fake]
    # Only rotate the added cue interactions. Keep the correct early flags in x.
    gain = (f["32_aim"][:, :, :2] - f["16_aim"][:, :, :2]).clip(0)
    if key == "hold":
        gain = np.minimum(f["32_aim"][:, :, :2], f["16_aim"][:, :, :2])
    clear = f["32_range"][:, :, 2:4]
    interaction = [gain * flags[:, :, [i + 1, i]] for i in (0, 2, 4, 6)]
    return np.dstack([x, *interaction, gain * clear, gain * f["32_range"][:, :, 4:6]])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as a:
        valid = a["32_valid"] & a["ok"]
    with np.load(prior("data")) as f:
        f = dict(f)
    with np.load(arc("data")) as a:
        bank = dict(a)
    victim, gun, t, two, tie = order(b)
    r = np.flatnonzero(valid & ~tie & (t[:, 0] <= 128))
    col = victim[r, 0] * 5 + gun[r, 0] % 5
    clock = (t[r, 0] - 33) // 32
    mask = f["mask"][r] & ALLOW[col]
    y = (victim[r, 1, None] == V) & (gun[r, 1, None] == G) & two[r, None]
    aux = np.dstack([ROLE[col, :, :3], np.broadcast_to(TIME[clock, None], (len(r), 50, 2))])
    out = {}
    for name, scale in SHARE.items():
        feat = features(f, bank, name)
        rows = np.r_[np.flatnonzero(valid), r]
        n = len(rows) - len(r)
        m = np.vstack([f["mask"][rows[:n]], mask])
        target = np.vstack([f["y"][rows[:n]], y])
        data = feat[rows].copy()
        size = data.shape[2]
        indicator = np.zeros((*data.shape[:2], 1))
        indicator[n:] = 3
        spec = data[:, :, 1:] * (indicator / 3) * scale
        data = np.dstack([data, indicator, spec])
        x = gpu(np.dstack([data, np.pad(aux, ((n, 0), (0, 0), (0, 0)))]))
        for split in SPLITS:
            tr = b[split + "_tr"][:, rows]
            w = np.vstack(
                [
                    solve(x, gpu(m), gpu(target), part).cpu().numpy()[:, :, 0]
                    for part in np.array_split(tr, (len(tr) + 3) // 4)
                ]
            )
            w[:, 0] += 3 * w[:, size]
            w[:, 1:size] += scale * w[:, size + 1 : -5]
            out[split + "_" + name] = np.c_[w[:, :size], w[:, -5:]]
        print(name)
    np.savez(store("source"), **out)


if __name__ == "__main__":
    main()
