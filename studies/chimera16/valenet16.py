"""Can nearby openings explain the next pair, return kill and survival?

Replay the original Tarn conditional as Current. Use the same three
seeds, training labels, 50 legal actor pairs before masking, two timing
windows and fixed input width. Replace the unused 24 channels with both
directions of Umber's 11 nearby opening features. Keep historical cue,
formation and support blocks. Unchanged opening probabilities for every
model come from Umber's blend timing and Pine player assignment.

Stone and Screen isolate static and smoke-filtered coverage. Incorrect
rotates the displacing actor. Still removes advance, Echo uses earlier
sensory cues, Prior lags the cues and Replace rotates them. Detached
omits first event supervision. Flat ignores the first time bin and
Single removes actor messages. All probabilities are development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from gapfresh16 import rotate
from havennet16 import pack
from history16 import OUT
from islegrid16 import I, J
from keelnet16 import SPLITS, scheme
from larchnet16 import forecast, one, truth
from marshmix16 import norm
from northprior16 import path as prior
from shoalnet16 import design as action
from tarnnet16 import inputs as base
from umberpeek16 import design as openings

MAIN = ("current", "scan", "drive")
TEST = ("stone", "screen", "incorrect", "still", "echo", "prior", "replace", "detached", "flat", "single")


def path(split, key):
    return OUT / f"valenet-{split}-{key}-local.npz"


def first(split, r):
    with np.load(prior(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        shares = norm(f["edge_blend"].astype(float), 2)
    with np.load(OUT / f"umbereval-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prob = f["first"].reshape(len(r), 2, -1).sum(2, keepdims=True)
    return shares * prob


def inputs():
    z, b = base()
    for name, key, field in [
        ("tarnroute", "nav", "x"),
        ("tarnroute-rays", "rays", "probe"),
        ("umberline", "open", "probe"),
    ]:
        with np.load(OUT / f"{name}-local.npz") as f:
            for k in ("r", "valid"):
                np.testing.assert_array_equal(z[k], f[k])
            b[key] = f[field]
    peer = rotate(z["valid"].reshape(-1, 10, 5).any(2))
    b["order"] = peer[:, I] * 5 + J % 5
    return z, b


def design(z, b, key):
    v = action(z, b, "team")["action"]
    if key != "current":
        model = key if key in ("scan", "stone", "screen", "still", "incorrect", "echo", "prior", "replace") else "drive"
        cue = openings(z, b, model)["cue"]
        v[:, :, 30:41] = cue[:, :, :11]
        v[:, :, 60:71] = cue[:, :, 11:]
    assert not v[~z["valid"]].any() and np.isfinite(v).all()
    return dict(z, base=np.concatenate([z["base"], v], axis=2))


def train(z, split, key, output=path, learn=one, apply=forecast):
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
        net, x = learn(data, key, seed)
        results = []
        for s in range(0, len(x), 512):
            a = slice(s, s + 512)
            cond, timed, returns, allprobs = apply(net, x[a], live[a], p[a])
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
    np.savez(output(split, key), r=z["r"][use], **out)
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
