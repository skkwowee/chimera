"""Akaganeite. Can shot cadence identify which player will get hurt?

Expand the direct per-player model with prefix fire intervals,
incoming and outgoing gun damage, and demo step reports for both
players in every cell. Add indicators for changes in head or body
lines and alignment since the initial reading. All arms receive
the same baseline including recent activity and projected lines.
Time and identity controls affect only the extra channels. The
Borrow control cycles them among living teammates when possible,
retaining actual pair geometry. Spectator development only.
"""

import time
from hashlib import sha256

import numpy as np
from akaganeiteinjury16 import (
    CACHE,
    SEEDS,
    bank,
    development,
    fit,
    groups,
    injury,
    inputs,
    players,
    read,
    tensor,
    torch,
)
from ferberiteduel16 import local
from ramsdellitepulse16 import histories

FILE = CACHE / "akaganeitetempo-details-local.npz"
MAIN = ("tempo", "blank", "fire")
TEST = ("old", "borrowed", "steps", "wounds", "lines")


def extras(z, b):
    row = np.arange(len(z["r"]))[:, None]
    slots = local(z)
    shot, hurt, step = [x[row, slots] for x in histories(z)]
    v = b["base"]
    anchor = z["anchor"]
    change = v[:, :, :, [19, 25, 27, 29, 45, 51, 53, 55]] - v[anchor][:, :, :, [19, 25, 27, 29, 45, 51, 53, 55]]
    return dict(fire=shot, wounds=hurt, steps=step), change


def features(z, b, key, base, extra):
    parts, change = extra
    h = np.concatenate([v if key in ("tempo", "borrowed", "old", k) else np.zeros_like(v) for k, v in parts.items()], 2)
    if key == "old":
        h = h[z["anchor"]]
    if key == "borrowed":
        ok = players(z)[:, :, 5].reshape(-1, 2, 5) > 0
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        donor = (np.arange(5) + 1 + ok[:, :, order].argmax(3)) % 5
        h = h.reshape(len(h), 2, 5, -1)[np.arange(len(h))[:, None, None], np.arange(2)[:, None], donor].reshape(h.shape)
    if key not in ("tempo", "lines", "borrowed"):
        change = np.zeros_like(change)
    a = np.broadcast_to(h[:, :5, None], (*base.shape[:3], h.shape[-1]))
    c = np.broadcast_to(h[:, None, 5:], a.shape)
    block = np.concatenate([a, c, change], 3).clip(-4, 4) * b["possible"][..., None]
    return np.concatenate([base, block], 3)


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    actual, first, _ = injury(z)
    b = bank(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    assert not ((actual[:, :, :15].reshape(*mask.shape, 3).sum(3) > 0) & ~mask).any()
    y = tensor(actual)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    base = inputs(z, b, "direct")
    for key in MAIN + TEST:
        x = tensor(features(z, b, key, base, extra))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te, "direct", seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            assert (q[:, :, :15].reshape(*mask.shape, 3).sum(3)[~mask] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((q - actual) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
