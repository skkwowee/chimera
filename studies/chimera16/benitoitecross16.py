"""Benitoite. Can other players punish the shooter?

Evaluate all 25 potential opposing pairs in both directions. For a
candidate shooter and victim, exclude the victim and summarize the
remaining opponents' projected lines on that shooter and the shooter's
lines on them. Repeat in reverse. Suppress blocked and smoky lines.
Recent shot and step pulses are demo events. Current flash and weapon
readiness are proxies, not a forecast of hearing or recovered attention.
Primary is the 21-class first-hit clean conversion Brier for Cross
against Blank. Both have the same input width and initialization.
Trade is a sparse secondary goal. No real path or future pose used.
"""

import numpy as np
from benitoitenet16 import OUT, SPLIT, data, design, run, tensor, torch
from benitoitenet16 import path as previous
from benitoiterays16 import RAYS

MAIN = ("cross", "blank", "focus")
TEST = ("fan", "rotate", "swap", "pause", "veil", "blind", "noear", "other", "early", "long")


def path(s, k):
    return OUT / f"benitoitecross-{s}-{k}-local.npz"


def pulses(z):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, i, _, gun, kind, _ = f["events"].astype("i8").T
    clock = (z["r"][:, None].astype("i8") * 10 + z["order"]) * 10**7 + z["tick"][:, None]
    out = []
    for ok in ((kind == 2) & (gun == 1), kind == 3):
        use = ok & (i >= 0)
        at = np.sort((10 * r[use] + i[use]) * 10**7 + t[use])
        out.append(np.searchsorted(at, clock + 1) > np.searchsorted(at, clock - 31))
    return np.stack(out, -1)


def support(z, k):
    pos = z["pos"][:, 2]
    live = pos[:, :, 5] > 0
    equipped = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0)
    ready = equipped & ((pos[:, :, 14] <= 0) | (k == "blind"))
    gun, step = z["pulses"].transpose(2, 0, 1)
    rays = z["matrix"]
    if k == "pause":
        rays = np.broadcast_to(rays[..., :1, :], rays.shape)
    light, smoke, aim = np.moveaxis(rays.astype("f"), -1, 0)
    lit = light if k == "veil" else light * (1 - smoke)
    point = lit * aim

    def around(t):
        # Axes are the shooter, each possible opponent and time.
        direct = point[:, t]
        danger = point[:, 1 - t]
        open_line = lit[:, 1 - t]
        opposing = slice(5, 10) if t == 0 else slice(0, 5)
        if t:
            direct, danger, open_line = [a.swapaxes(1, 2) for a in (direct, danger, open_line)]
        risk = danger * ready[:, None, opposing, None]
        options = []

        def exclude(x):
            # Max over the four opponents other than this victim.
            i = x.argmax(2)
            high = x.max(2)
            second = np.partition(x, 3, axis=2)[:, :, 3]
            return np.where(i[:, :, None] == np.arange(5)[None, None, :, None], second[:, :, None], high[:, :, None])

        for v in (risk, direct, open_line):
            options.append(exclude(v))
        for v in (danger, risk * gun[:, None, opposing, None], risk * step[:, None, opposing, None], risk * direct):
            options.append(exclude(v.max(3, keepdims=True)))
        options.append((risk.sum(2, keepdims=True) - risk).clip(0, 2))
        packed = np.concatenate(options, 3)
        return packed.swapaxes(1, 2) if t else packed

    raw = np.stack([around(0), around(1)], 3)
    n = len(pos)
    a = raw[np.arange(n)[:, None], z["i"] % 5]
    if k == "early":
        a[..., ~np.isin(np.arange(a.shape[-1]), [0, 6, 12, 22])] = 0
    if k == "rotate":
        grid = np.arange(5)
        alt = np.where(live[:, None, 5:], (grid - grid[:, None] - 1) % 5, 10).argmin(2)
        a = a[np.arange(n)[:, None, None], np.arange(2)[None, :, None], alt[:, None, :]]
    if k == "swap":
        a = a[:, ::-1].copy()
    if k == "focus":
        a[..., 6:] = 0
    if k == "other":
        a[..., 0, :] = 0
    if k == "noear":
        a[..., 19:21] = 0
    a *= live[:, None, 5:, None, None]
    return a.reshape(n, 2, 5, -1).astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
    z["pulses"] = pulses(z)
    with np.load(RAYS) as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(z[key], f[key])
        z["matrix"] = f["rays"]
    y = tensor(z["outcome"])
    x, e = design(z, "fan")
    bank = {}
    for s in SPLIT:
        for k in MAIN + (TEST if s == "strict" else ()):
            if k == "fan":
                q = run(z, s, k, (x, e, y))
                with np.load(previous(s, k)) as f:
                    np.testing.assert_array_equal(f["pred"], q)
                print("fan identical", flush=True)
                continue
            if k not in bank:
                if k == "long":
                    bank[k] = bank["cross"]
                elif k == "blank":
                    bank[k] = torch.zeros_like(bank["cross"])
                else:
                    bank[k] = tensor(support(z, k))
            h = bank[k]
            args = (torch.cat([x, h.amax(2)], -1), torch.cat([e[..., :-1], h, e[..., -1:]], -1), y)
            q = run(z, s, k, args)
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)


if __name__ == "__main__":
    main()
