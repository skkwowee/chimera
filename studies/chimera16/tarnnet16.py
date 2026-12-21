"""Can projected helpers and allied formation improve the second kill?

Keep Shoal timing and the original Pine assignments for the first kill.
Learn a conditional answer and survival with Larch's shared 50-pair
encoder. Current means movement and position within the formation,
route cost between players and support against the same target. Full
adds historical turns and approach after candidate sensory events.
Blank preserves the new network width with all added features zero.
Lag, peer, mismatch, swap, stale and equal are Shoal controls. Uncoupled
removes the learned query-key interaction. Flat ignores the opening
clock. Plain also removes actor bonuses. Detached learns only replies
and residual survival. Clock and root change training round weights.

Each forecast sums over both time windows and every possible directed
opener. Given is an explicitly retrospective diagnostic. All sources
are development. No held future, awareness or intent is used as input.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from havennet16 import pack
from history16 import OUT
from keelnet16 import SPLITS, read, scheme
from larchnet16 import forecast, one, truth
from marshmix16 import norm
from northprior16 import path as prior
from shoalgrid16 import FILE
from shoalnet16 import design as add
from shoalnet16 import path as timing

MAIN = ("current", "full", "blank")
TEST = (
    "path",
    "shape",
    "lag",
    "peer",
    "mismatch",
    "swap",
    "stale",
    "equal",
    "uncoupled",
    "flat",
    "plain",
    "detached",
    "root",
    "clock",
)


def path(split, key):
    return OUT / f"tarnnet-{split}-{key}-local.npz"


def first(split, r):
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        shares = norm(f["edge_blend"].astype(float), 2)
    with np.load(timing(split, "team")) as f:
        np.testing.assert_array_equal(r, f["r"])
        chance = f["p260"].astype(float).reshape(len(r), 2, -1).sum(2, keepdims=True)
    return shares * chance


def inputs():
    z = read()
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(z["r"], b["r"])
    return z, b


def design(z, b, key):
    v = add(z, b, key)["action"]
    return dict(z, base=np.concatenate([z["base"], v], axis=2))


def train(z, split, key):
    start = time.monotonic()
    pack0 = pack(z, "linked", split)
    train, test = pack0[:2]
    use = test.any(0)
    labels = truth(z)
    weight = tensor(scheme(z["group"], train, test, key))
    data = (pack0, labels, weight)
    p = tensor(first(split, z["r"][use]).astype("f"))
    live = pack0[3][tensor(use)]
    actual = tensor(use)
    where = labels[0][actual] + 50 * labels[1][actual]
    outs = []
    for seed in SEEDS:
        net, x = one(data, key, seed)
        results = []
        for s in range(0, len(x), 512):
            a = slice(s, s + 512)
            cond, timed, returns, allprobs = forecast(net, x[a], live[a], p[a])
            diag = allprobs[torch.arange(len(cond), device=DEVICE), where[a]]
            results.append(tuple([cond, timed, returns, diag]))
        outs.append([torch.cat(vals) for vals in zip(*results, strict=True)])
    out = {
        k: torch.stack(vals).mean(0).cpu().numpy()
        for k, vals in zip(["cond", "timed", "returns", "given"], zip(*outs, strict=True), strict=True)
    }
    np.testing.assert_allclose(out["cond"].sum(3), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(out["timed"].sum(1), p.cpu().numpy().sum((1, 2)), atol=1.0e-6)
    np.testing.assert_allclose(out["returns"].sum(1), (out["cond"][..., 4] * p.cpu().numpy()).sum((1, 2)), atol=1.0e-6)
    assert not (out["timed"][:, :100].reshape(-1, 50, 2) * ~z["valid"][use, :, None]).any()
    np.savez(path(split, key), r=z["r"][use], **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, b = inputs()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            train(design(z, b, key), split, key)
