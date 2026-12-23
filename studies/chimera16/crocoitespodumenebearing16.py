"""Spatial cues anchored to current source poses. Spectator diagnostics only."""

import numpy as np
from crocoitebondscore16 import OUT
from crocoitephenakiteroll16 import RAY, events, rotate
from crocoitespodumenenet16 import RAW, ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitespodumenebearing-local.npz"
NAMES = ["positive", "negative", "any", "new", "engage", "outgoing", "death", "kill"]


def wrap(v):
    return (v + 180) % 360 - 180


def spatial(z, a):
    q, j, s, u = a["q"], a["j"], a["s"], a["u"]
    with np.load(RAW) as b, np.load(RAY) as c:
        x = b["x"]
        current = x[q, 4 * j]
        end = x[q, 4 * j + 4, u]
        seen = c["seen"][q, 4 * j, u]
        line = c["line"][q, 4 * j, u]
        threat = c["seen"][q, 4 * j, :, u]
    ix = np.arange(len(q)), u
    selfpose = current[ix]
    alive = current[:, :, 5] > 0
    enemy = (u[:, None] // 5 != np.arange(10) // 5) & alive
    mate = ~enemy & alive & (np.arange(10) != u[:, None])
    dx, dy, dz = (current[:, :, :3] - selfpose[:, None, :3]).transpose(2, 0, 1)
    dist = np.sqrt(dx**2 + dy**2 + dz**2)
    angle = wrap(np.degrees(np.arctan2(dy, dx)) - selfpose[:, 3, None])
    delta = wrap(end[:, 3] - selfpose[:, 3])
    y = a["y"]
    labels = np.c_[(delta >= 20) & (end[:, 5] > 0), (delta <= -20) & (end[:, 5] > 0), y[:, [9, 10, 7, 8, 5, 6]]].astype(
        "f"
    )
    np.testing.assert_array_equal(labels[:, :2].sum(1), labels[:, 2])
    clock = (
        (100 * z["r"][s[q], None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[q], None] + 32 * (j[:, None] + 1)
    )
    count = events(z)
    perm = rotate(alive)

    def signal(name, h):
        return count(name, h - 16, h, clock) > 0

    cache = {(name, h): signal(name, h) for name in ("step", "shot") for h in (0, -16, -32)}

    def unseen(name):
        radius = 1100 if name == "step" else 2500
        return (enemy & ~seen & (dist < radius) & (np.abs(angle) > 20) & (cache[name, 0] | cache[name, -16])).any(1)

    with np.load(OUT / "demosound-local.npz") as demo:
        available = demo["available"][z["r"][s[q]]].astype(bool)
    flags = dict(step=unseen("step") & available, gun=unseen("shot"), clear=~seen.any(1) & (selfpose[:, 14] <= 0))

    def vector(mask, scale, direction):
        w = mask * np.exp(-dist / scale)
        rad = np.radians(direction)
        return np.c_[
            w.max(1), w.sum(1), (w * np.sin(rad)).sum(1), (w * np.cos(rad)).sum(1), (w * dz.clip(-200, 200)).sum(1)
        ]

    context = np.column_stack([vector(mask, 900, angle) for mask in (enemy, mate, seen, threat, line, enemy & ~seen)])

    def extra(mode):
        parts = [context if mode != "plain" else context * 0]
        for name in ("step", "shot"):
            for h in (0, -16):
                cue = cache[name, h - 16 if mode == "earlier" else h]
                if mode == "wrong":
                    cue = np.take_along_axis(cue, perm, 1)
                for side, mask in (("hidden", enemy & ~seen), ("seen", enemy & seen), ("ally", mate)):
                    use = mode not in ("plain", "context", name, side)
                    direction = angle if mode != "flip" else angle * np.where(q % 2 == 0, -1, 1)[:, None]
                    parts.append(vector(mask & cue & use, 500 if name == "step" else 1300, direction))
        return np.column_stack(parts).astype("f")

    return labels, flags, extra


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    base = make("outside")
    i = a["s"][a["q"]]
    labels, flags, extra = spatial(z, a)
    a.update(flags, y=labels)
    print({k: v.sum() for k, v in flags.items()}, flush=True)
    inputs = {
        k: np.c_[base, extra(k)]
        for k in ("full", "plain", "context", "shot", "step", "hidden", "ally", "earlier", "wrong", "flip")
    }
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in inputs.items():
            a[split + "_" + mode] = fit(x, labels, tr[:, i], te[:, i], 929, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
