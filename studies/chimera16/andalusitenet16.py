"""Andalusite. Joint trade prediction at three stages of the fight.

Forecast opening victim, shooter and trader before a death occurs,
pooled across all injury ages within the same game folds. Retain
per-seed conditional casualty probabilities. Integrate identities
inside each seed. As an initial estimate of a surviving trade,
condition responder survival on the first victim, independent of
who killed them. Check this approximation against observed outcomes.
All inputs use development spectator history through the pause.
"""

import time

import numpy as np
import torch
from axinitepair16 import J, load
from scapolitenet16 import cause, fit, response
from vesuvianitewalk16 import CACHE, SEEDS, SPLITS, bank, prepared, targets, tensor

MAIN = ("fresh", "here", "rotate")
TEST = ("silent", "motion", "solo", "walk", "kill", "trade")


def path(s, k):
    return CACHE / f"andalusitenet-{s}-{k}-local.npz"


def save(z, file, p):
    n = len(z["r"])
    i = np.arange(10)
    mates = (i // 5)[:, None] * 5 + np.arange(5)
    risk = p[:, :, 11:111].reshape(len(p), n, 10, 10)
    law = p[:, :, 422:].reshape(len(p), n, 10, 5, 5)
    after = risk[:, :, i[:, None], mates]
    safe = (law.sum(3) * (1 - after)).reshape(len(p), n, 2, 5, 5).sum(3).reshape(len(p), n, 10)
    pair = p[:, :, :10, None] * p[:, :, 352:412].reshape(len(p), n, 10, 6)
    loss = pair[:, :, :, :5] * risk[:, :, i[:, None], J]
    t = law.mean(0)
    assert not t[:, i, :, i % 5].any()
    assert np.all(t.sum(3) <= pair.mean(0)[:, :, :5] + 1.0e-6)
    np.testing.assert_allclose(law.sum((2, 3, 4)), p[:, :, 412:422].sum(2), atol=2.0e-6)
    assert (safe <= p[:, :, 412:422] + 1.0e-6).all()
    np.savez(
        file,
        **{k: z[k] for k in ("r", "tick", "v", "age")},
        prior=p[:, :, :111],
        triple=t,
        pair=pair.mean(0),
        loss=loss.mean(0),
        safe=safe.mean(0),
        direct=p[:, :, 111].mean(0),
    )


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = bank()
    if "frag" not in z:
        z["frag"] = load()["frag"]
    m = np.ones(len(z["r"]), dtype=bool)
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
        tensor(cause(z)),
        tensor(response(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x, rel = prepared(z, key if key not in ("kill", "trade") else "fresh")
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
