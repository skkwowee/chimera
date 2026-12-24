"""Competing candidates for the return kill, including the option that nobody trades."""

import numpy as np
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurchoice16 import gpu, solve
from crocoiteeuclasespurfield16 import relay, store
from scipy.special import softmax


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]

    counts = f["live"].reshape(-1, 2, 5).sum(2)
    a = read("data")

    event = a["kill"] > 0

    ray = read("ray", relay)
    sel = np.flatnonzero(event)
    g = a["g"][sel, None]
    v = a["v"][sel, None]
    h = v // 5 * 5 + np.arange(5)
    i = sel[:, None]
    legal = f["live"][i, h] & (h != v)
    mask = np.c_[np.ones(len(sel), bool), legal]
    label = np.c_[a["trade"][sel] < 0, h == a["reply"][sel, None]]
    assert (label.sum(1) == 1).all() and (label <= mask).all()
    pos = n["x"][:, :, :, 2:5].astype(float)

    def dist(s, t, j=-1):
        return np.linalg.norm(pos[i, j, s] - pos[i, j, t], axis=2)

    def aim(s, t, key="0"):
        return np.exp(-ray["angle" + key][i, s, t] / 15)

    def seen(s, t, key="0"):
        return ray["wall" + key][i, s, t] & ~ray["smoke" + key][i, s, t]

    def look(slot, key="0"):
        focus = aim(slot, g, key)
        wall = seen(h, g, key)
        return [wall, focus, wall * focus * (1 - ray["flash" + key][i, slot] / 2).clip(0, 1), aim(g, h, key)]

    def history(slot):
        action = n["cue"].reshape(len(src), 2, 16, 10, 2).any(2)
        return [aim(slot, g, lag) for lag in ("8", "16", "32")] + [
            action[i, t, slot, l] * 1.0 for l in range(2) for t in range(2)
        ]

    alt = h.copy()
    for shift in range(4, 0, -1):
        u = (h + shift) % 5 + v // 5 * 5
        alt = np.where(f["live"][i, u] & (u != v), u, alt)
    base = [h >= 0, h >= 5, n["x"][i, -1, h, 0] / 100, a["gear"][i, h], np.broadcast_to(counts[i, g // 5] / 5, h.shape)]
    near = [np.exp(-dist(s, t) / 700) for s, t in [(h, g), (h, v), (g, v)]]
    motion = base + near + [near[0] * near[1], (dist(h, g, 0) - dist(h, g)).clip(-150, 150) / 100]
    view = motion + look(h)
    out = dict(sel=sel, label=label, mask=mask)
    for name, parts in dict(
        base=base,
        motion=motion,
        view=view,
        lag=motion + look(h, "32"),
        swap=motion + look(alt),
        action=view + history(h),
        wrong=view + history(alt),
    ).items():
        x = np.pad(np.stack(np.broadcast_arrays(*parts), 2), ((0, 0), (1, 0), (0, 0)))
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, src[sel]]
            te = b[k + "te"][:, src[sel]].argmax(0)
            w = solve(gpu(x), gpu(mask).bool(), gpu(label), tr)
            logits = np.einsum("ijk,ik->ij", x, w[te])
            out[k + name] = softmax(np.where(mask, logits, -np.inf), axis=1)
        print(name)
    np.savez(store("rescue"), **out)


if __name__ == "__main__":
    main()
