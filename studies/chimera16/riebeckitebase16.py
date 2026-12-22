"""Riebeckite. Refit two earlier development comparators.

Reproduce the Crocidolite Flat finisher distribution and
Lepidocrocite association terms for every held reading.
Save only the forecasts needed here. Training uses the same
development folds, seeds, player grid and trajectories as before.
"""

import time
from hashlib import sha256

import numpy as np
from crocidolitefinish16 import (
    CACHE,
    SEEDS,
    bank,
    development,
    extras,
    fit,
    grid,
    groups,
    injury,
    pack,
    read,
    targets,
    tensor,
    torch,
)
from lepidocrociteopponent16 import fit as association

FILE = CACHE / "riebeckitebase-reference-local.npz"


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    paths = tensor(targets(z)[0])
    y = injury(z)[0]
    level = np.concatenate([y[:, :, 15:], y[:, :, :15].reshape(-1, 10, 5, 3).sum(2)], 2).argmax(2)
    joint = tensor(4 * level[:, :5, None] + level[:, None, 5:])
    outcome = tensor(y)
    b = bank(z)
    live = tensor(np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1))
    x = tensor(grid(z, b, "context", extras(z, b)))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for s, (tr, te) in groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])):
        assert not (tr & te).any()
        np.testing.assert_array_equal(te.sum(0), 1)
        a = torch.stack([association(x, live, outcome, joint, tr, te, "context", seed) for seed in SEEDS]).mean(0)
        p = torch.stack([fit(x, live, paths, tr, te, "flat", seed) for seed in SEEDS]).mean(0)
        cross = a.cpu().numpy()[:, 160:].copy()
        q = pack(p.cpu().numpy())
        np.testing.assert_allclose(q[:, :, :21].sum(2), 1, atol=2e-6)
        assert np.isfinite(cross).all()
        digest.update(cross.tobytes())
        digest.update(q.tobytes())
        save[s + "_cross"] = cross
        save[s + "_flat"] = q
        print(s, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
