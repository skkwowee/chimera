"""Andalusite. Can precise gun timing improve early damage forecasts?

Use only slots left empty by Rhenite, keeping dimensions, seeds,
dropout and projected view inputs unchanged. Compare recent 600-unit
gun reports at exact ticks vs timestamps placed at eight-tick bucket
centres, holding report counts fixed. Existing broad sound and
coarse personal action history remain in all models. Own fire and
opponent gun reports are separate. No inferred enemy bearing or ID
enters through the new channels. Replay-only development experiment.
"""

import time

import numpy as np
import torch
from andalusitesound16 import BANK
from ilmeniteten16 import indices
from vesuvianitewalk16 import CACHE, SEEDS, SPLITS, bank, fit, prepared, targets, tensor

MAIN = ("exact", "coarse", "empty")
TEST = ("own", "both", "steps", "peer", "open", "broad", "back")


def path(s, k):
    return CACHE / f"andalusiteear-{s}-{k}-local.npz"


def load():
    z = bank()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        for k in ("near", "own", "open", "broad"):
            z["ear_" + k] = np.unpackbits(f[k], axis=-1).astype(bool)
    return z


def stamp(flags, k):
    age = np.arange(32, dtype=np.float32)
    if k == "coarse":
        age = 8 * (age // 8) + 3.5
    if k == "back":
        age = 31 - age
    when = np.where(flags, age, 64)
    last = when.min(2)
    count = flags.sum(2)
    first = np.where(flags, age, -1).max(2)
    end = last.clip(0, 32)
    gap = np.maximum(first - end, 0)
    return np.stack(
        [
            count > 0,
            count,
            1 - end / 32,
            np.exp(-last / 4),
            np.exp(-last / 12),
            gap / 32,
            (count > 1) * np.exp(-last / 6),
            np.where(count, (32 - first) / 32, 0),
        ],
        2,
    ).astype("f")


def inputs(z, k):
    x, e = prepared(z, "fresh")
    own = stamp(z["ear_own"], k)
    reports = z["ear_" + (k if k in ("broad", "open") else "near")][:, :, int(k != "steps")]
    extra = stamp(reports, k)
    if k == "peer":
        extra = extra[np.arange(len(extra))[:, None], indices(z["ten_live"])]
    assert not x[:, :, 24:40].count_nonzero().item()
    if k not in ("empty", "own"):
        x[:, :, 24:32] = tensor(extra)
    if k in ("own", "both"):
        x[:, :, 32:40] = tensor(own)
    return x, e


def save(z, file, p):
    n = len(z["r"])
    actor = p[:, :, 112:352].mean(0).reshape(n, 10, 24)[:, :, :12]
    hit = p[:, :, 352:].mean(0).reshape(n, 10, 5, 6)[:, :, :, 1]
    np.savez(
        file, **{k: z[k] for k in ("r", "tick", "v", "age")}, actor=actor, hit=hit, late=p[:, z["age"] == 32, :111]
    )


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    m = np.ones(len(z["age"]), bool)
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            ages = dict(single=[32], initial=[0], early=[16], recent=[16, 32]).get(key, [0, 16, 32])
            tr = z["train_" + s] & np.isin(z["age"], ages)
            split = tr[valid], te[valid]
            x, rel = inputs(z, key)
            p = torch.stack([fit(x, rel, *args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 652)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
