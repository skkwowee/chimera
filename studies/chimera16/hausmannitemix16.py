"""Hausmannite. Which part of the first reaction update matters?

Hold elapsed time, eligibility and feature budget fixed. Starting
from Frozen, refresh one subset of the input at a time. Actor and
Killer use the named player's current health, equipment, movement,
shots, aim and present and earlier lines to the other person. Rays
uses updated sight and motion projections for the initial duel.
Surround uses the updated lanes with the killer's surviving allies.
Reports is the anonymous emission and aim-change block for the duel.
Each block already has a lagged version from the original look. Joint
combines the actor and duel projections. Use the direct 22-way head.
This is a feature diagnostic on development data. Blocks share cues.
"""

import time
from hashlib import sha256

import numpy as np
from hausmannitegate16 import CACHE, SEEDS, development, features, fit, groups, outcomes, read, tensor, torch

FILE = CACHE / "hausmannitemix-fresh-local.npz"
MAIN = ("joint", "actor", "frozen")
TEST = ("killer", "reports", "rays", "surround", "team", "distance", "both", "view", "motion", "refresh")


def channels(z):
    a = z["base"].shape[-1]
    assert a == 47
    b = a + z["compact"].shape[-1]
    c = b + z["motion"].shape[-1]
    d = b + z["audio"].shape[-1]
    e = d + z["support"].shape[-1]
    f = b + z["static"].shape[-1]
    ix = np.arange(e)
    return dict(
        joint=np.r_[28:a, b:c],
        actor=ix[28:a],
        killer=ix[9:28],
        reports=ix[c:d],
        rays=ix[b:c],
        surround=ix[d:e],
        team=ix[a:b],
        distance=ix[:9],
        both=ix[9:a],
        view=ix[b:f],
        motion=ix[f:c],
        refresh=ix,
        frozen=ix[:0],
    )


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx = outcomes(z)
    truth = tensor(idx)
    first = tensor(z["first"])
    live = tensor(z["live"])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    fresh = tensor(features(z, "direct"))
    frozen = tensor(features(z, "frozen"))
    np.testing.assert_array_equal(fresh[z["dt"] == 0].cpu(), frozen[z["dt"] == 0].cpu())
    ix = channels(z)
    digest = sha256()
    for key in MAIN + TEST:
        x = frozen.clone()
        pos = tensor(ix[key])
        x[:, :, pos] = fresh[:, :, pos]
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = (
                torch.stack([fit(x, live, truth, first, tr, te, "direct", seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()[:, :22]
            )
            np.testing.assert_allclose(q.sum(1), 1, atol=2.0e-6)
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            print(s, key, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
