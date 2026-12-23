"""Directed aim over three pre-impact poses. Controls retain reported damage and duel."""

import numpy as np
from crocoitebranchduel16 import ROOT, at, development, enrich, fit, g, sample, targets, tensor, torch
from crocoiteonsetnet16 import degrees, rays, rotate

FILE = ROOT / "crocoiterolenet-track-local.npz"


def traces(z):
    slot = np.arange(10)
    opposed = slot[:, None] // 5 != slot // 5
    obs = rays(z)
    out = []
    for n, t in enumerate((-32, -16, -1)):
        a = at(z, t)
        aim = degrees(a)
        visible = obs[:, n, :, :, 0] & opposed & (a[:, :, 14, None] <= 0)
        line = visible * np.exp(-aim / 10)
        fine = visible * np.exp(-aim / 2.5)
        out.append(np.stack([line, line.transpose(0, 2, 1), fine, fine.transpose(0, 2, 1)], 3))
    return np.stack(out, 3).astype("f")


def design(z):
    base = enrich(z)
    hist = traces(z)
    peer = rotate(z["live"])
    row = np.arange(len(peer))[:, None, None]

    def make(mode):
        x, e = base("mute" if mode == "mute" else "full")
        assert x.shape[-1] == 45 and e.shape[-1] == 13
        if mode == "blind":
            e[:, :, :, 7:] = 0
        if mode == "still":
            x[:, :, 11:18] = 0
            x[:, :, 24:30] = 0
        if mode == "wall":
            e[:, :, :, 7::2] += e[:, :, :, 8::2]
            e[:, :, :, 8::2] = 0
        if mode == "noflash":
            x[:, :, 8] = 0
        if mode == "rotate":
            v = hist[row, peer[:, :, None], peer[:, None, :]]
        elif mode in ("current", "past"):
            v = np.repeat(hist[:, :, :, [2 if mode == "current" else 1]], 3, 3)
        elif mode == "blank":
            v = np.zeros_like(hist)
        elif mode == "track":
            v = hist
        else:
            return x, e
        return x, torch.cat([e, tensor(v.reshape(len(v), 10, 10, -1))], 3)

    return make


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = design(z)
    code = targets(z)[0][:, :, 3].astype(np.int64) @ (1 << np.arange(10))
    y = tensor(code)
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("track", "current", "past", "rotate", "blank", "blind", "still", "mute", "wall", "noflash"):
            if split != "strict" and mode in ("wall", "noflash", "past", "blank"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, "pair") for seed in (221, 222)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-5)
            save[split + "_" + mode] = p
            print(split, mode, -np.log(p[np.arange(len(p)), code].clip(1e-12)).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
