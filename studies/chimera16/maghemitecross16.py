"""Maghemite. Compare each duel against the other simultaneous lines.

Each pair gets its actor's pressure and the reverse. For both
players, compare that engagement with their best competing target
and with the strongest other threat to their intended opponent.
Separate facing, opportunity to shoot, alignment and exposure.
All use sampled prefix information and frozen-smoke projections.
Controls keep the Ramsdellite summaries and current pair features
while changing the new comparison block only. Wrong cyclically
borrows another active player's comparisons where possible.
Direct readout in all arms. Same widths and draws. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from maghemitepair16 import BANK, CACHE, SEEDS, development, fit, groups, inputs, read, target, tensor, torch

FILE = CACHE / "maghemitecross-compete-local.npz"
MAIN = ("compete", "empty", "borrow")
TEST = ("old", "still", "attack", "defend")


def alternate(score):
    # Candidate cells (row, column) against other columns of this row,
    # then other rows of this column, excluding the cell being scored.
    eye = np.eye(5, dtype=bool)
    a = np.where(eye, 0.0, score[:, :, None, :]).max(3)
    b = np.where(eye[None, :, :, None], 0.0, score[:, None, :, :]).max(2)
    return a, b


def compare(b, key):
    base = b["base"]
    projection = b["stale" if key == "old" else "fresh"]

    def side(s):
        u = base[..., 6 + 26 * s : 32 + 26 * s]
        v = projection[..., 6 * s : 6 * s + 6]
        aimed = u[..., 23]
        if key != "still":
            aimed = np.maximum(aimed, v[..., 2:4].max(3))
        return aimed * u[..., 6], aimed * u[..., 11], u[..., 13], u[..., 12]

    forward = side(0)
    reverse = side(1)
    fields = []
    for i, (f, g) in enumerate(zip(forward, reverse, strict=True)):
        for offset, x, y in ((0, f, g), (1, g, f)):
            a, d = alternate(x)
            items = (a, d, x - a, x * d, x * (1 - a), y * d) if i == 0 else (a, d, x - a)
            if key == ("attack" if offset else "defend"):
                items = [np.zeros_like(f) for _ in items]
            fields.extend(items)
    v = np.stack(fields, 3).astype("f")
    if key == "empty":
        v[:] = 0
    if key == "borrow":
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        ok = b["possible"].any(2)
        donor = (np.arange(5) + 1 + ok[:, order].argmax(2)) % 5
        v = v[np.arange(len(ok))[:, None], donor]
    return v * b["possible"][..., None]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    quiet, lag, actual = target(z)
    with np.load(BANK) as f:
        b = dict(f)
    for k in ("r", "tick", "killer"):
        np.testing.assert_array_equal(b[k], z[k])
    assert not ((lag < 999) & ~b["possible"]).any()
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    y = tensor(actual)
    ok = tensor(b["possible"])
    use = tensor(quiet)
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x, h = inputs(z, b, "direct", quiet)
        edges = torch.cat([h, tensor(compare(b, key))], -1)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, edges, ok, use, y, tr, te, "direct", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            for v in (q[:, :6], q[:, 6:32], q[:, 32:]):
                np.testing.assert_allclose(v.sum(1), 1, atol=2e-6)
            assert (q[:, 6:31].reshape(lag.shape)[~(b["possible"] & quiet[:, :, None])] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = (q - actual) ** 2
            here = (z["dt"] == 16) & quiet.any(1)
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                [round(float(v[here].sum(1).mean()), 6) for v in (cost[:, :6], cost[:, 6:32], cost[:, 32:])],
                flush=True,
            )
        del x, edges
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
