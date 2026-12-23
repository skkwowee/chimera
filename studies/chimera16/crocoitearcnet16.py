"""Physical aim across every living opponent pair, development only.
Estimate ray miss distance against three points, using current pose,
duck and smoke proxies. Alternative targets are sums and maxima after
removing the current pair. Refit the two-second opening, reply and
remaining death model with no injury auxiliary weight.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align, k, rotate
from mimetiteweight16 import ROOT, build, development, g, prepare, targets, tensor, torch, train
from scoroditevalue16 import eye

FILE = ROOT / "crocoitearcnet-roster-local.npz"


def physical(z):
    with np.load(RAYS) as f:
        j = align(f, z)
        x = f["pose"][j]
        lines = f["rays"][j, :, :, 0]
    pos = eye(x)
    direction = k.position(x[:, None], 0)[1]
    live = z["live"]
    peer = rotate(live)
    a, b = np.indices((5, 5)).reshape(2, -1)
    b = b + 5
    rows = np.arange(len(live))[:, None]
    valid = live[:, a] & live[:, b]

    def part(u, v):
        delta = pos[:, v] - pos[:, u]
        ray = direction[:, u]
        fwd = ((delta * ray).sum(2) > 0) & valid

        def distance(drop):
            q = delta.copy()
            q[:, :, 2] -= drop
            return np.linalg.norm(np.cross(q, ray), axis=2)

        duck = x[:, v, 11]
        head = distance(0)
        body = np.minimum(distance(17 - 4 * duck), distance(31 - 8 * duck))
        raw = (
            np.stack([np.exp(-head / 9), np.exp(-body / 14), np.exp(-np.minimum(body, head) / 35)], 2) * fwd[:, :, None]
        )
        visible = lines[:, u, v, 1] & lines[:, u, v, 2] & (x[:, u, 14] <= 0)
        screen = raw * visible[:, :, None]
        q = screen[:, :, 2].reshape(-1, 5, 5)

        def rest(axis):
            top = q.max(axis, keepdims=True)
            nxt = np.partition(q, -2, axis=axis).take([-2], axis=axis)
            return [v.reshape(-1, 25) for v in (q.sum(axis, keepdims=True) - q, np.where(q == top, nxt, top))]

        return np.concatenate([raw, screen, np.stack(rest(2) + rest(1), 2)], 2).astype("f")

    left = part(a, b)
    right = part(b, a)
    ix = peer[:, a] * 5 + b - 5
    jx = a * 5 + peer[:, b] - 5

    def make(name):
        def piece(x, j):
            q = x[rows, j].copy() if name == "wrong" else x.copy()
            if name == "base":
                q *= 0
            if name == "pair":
                q[:, :, 6:] = 0
            if name == "screen":
                q[:, :, :3] = 0
            if name == "bare":
                q[:, :, 3:] = 0
            return q * valid[:, :, None]

        return tensor(np.concatenate([piece(left, ix), piece(right, jx)], 2))

    return make


def study(file, full, names, seeds):
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = build(inputs, z)("full") if full else inputs["stride"]
    geo = physical(z)
    a, b, *_, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    save = {key: z[key] for key in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in names:
            if split != "strict" and name not in ("base", "full", "pair"):
                continue
            inp = torch.cat([x, geo(name)], 2)
            p = np.mean([train(inp, y, tensor(a), tensor(b), tr, te, seed, 0.0) for seed in seeds], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(file, **save)


if __name__ == "__main__":
    study(FILE, False, ("base", "full", "pair", "wrong", "screen", "bare"), (761, 762))
