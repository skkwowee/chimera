"""Tantalite. Refit Smithsonite's damage, conversion and trade law.

Primary comparison uses added lateral openings including aim and
movement versus the same network with those blocks zeroed. Test
summed Brier for the first ordered damage pair over the next two
seconds on the 10,171 development readings with all sampled sight
lines blocked now and 250 ms earlier. Retain prior splits and seeds.
"""

import time
from hashlib import sha256

import numpy as np
from smithsonitefire16 import SEEDS, fit, groups, target, tensor, torch
from tantalitebank16 import OUT, development, read
from tantalitefeatures16 import design, features

FILE = OUT / "tantalitefire-angle-local.npz"
MAIN = ("full", "path", "hold", "distance")
CONTROL = ("opposite", "swapped", "delay", "stale", "ear", "mute", "wrong", "rewind", "noaux", "direct", "late")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    y, t, valid = target(z)
    hold = z["age"] == 128
    mask = ~z["seen"][hold].any((1, 2, 3))
    assert mask.sum() == 10171
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k][hold] for k in ("r", "tick")}
    f = {key: tensor(v) for key, v in features(z)}
    print("features ready", flush=True)
    for k in MAIN + CONTROL:
        x = design(f, k)
        assert x.dtype == torch.float32
        for s, (tr, te) in splits.items():
            if k in CONTROL and s != "strict":
                continue
            a = tr & hold if k == "late" else tr
            b = te & hold
            assert not (a & b).any()
            np.testing.assert_array_equal(b.sum(0), hold)
            start = time.monotonic()
            q = torch.stack([fit(x, valid, y, t, (a, b), k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert q.shape == (hold.sum(), 50, 12) and np.isfinite(q).all() and q.min() >= 0
            assert q[~valid.cpu().numpy()[hold]].max() < 1.0e-6
            for j, h in [(0, 1), (1, 3), (3, 5), (7, 9), (9, 10), (10, 12)]:
                assert q[:, :, j:h].sum((1, 2)).max() < 1.00001
            digest.update(q.tobytes())
            target_v = z["edge"][hold]
            delta = q[:, :, 0] - target_v
            err = (delta**2).sum(1) + delta.sum(1) ** 2
            print(s, k, round(time.monotonic() - start, 2), round(err[mask].mean(), 7), flush=True)
            width = 12 if s == "strict" and k == "full" else 5 if k in MAIN else 3 if k == "direct" else 1
            save[s + "_" + k] = q[:, :, :width].copy()
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
