"""Aster. Race to a released C4 proxy.

Estimate who is closest along the current motion vector at a possible
intercept. Compare the ten relative distances and predicted arrival
times. Use a reaction delay of .18 seconds and speed of 215 units/s
for detours, without assuming a straight path is traversable. These
are feature hypotheses. Controls replace the latest 250 ms velocity by
the preceding interval, reverse the estimate, remove comparisons, swap
derived race features, or remove the velocity terms from the added inputs.
All models retain the original actor geometry and motion channels.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from asterpick16 import OUT, SEEDS, SPLITS, data, development, fit, labels, splits, tensor
from asterpick16 import features as base
from gapfresh16 import rotate

MAIN = ("race", "stop")
TEST = ("prior", "reverse", "cycle", "own", "quiet")


def path(s, key):
    return OUT / f"asterpace-{s}-{key}-local.npz"


def features(t, b, key):
    x, z, live, hand = base(t, b, "nosound" if key == "quiet" else "chain")
    row = np.arange(len(x))[:, None]
    order = t["order"]
    ok = t["live"][row, order]
    u = t["pos"][row, order, :4, :3]
    velocity = 4 * (u[:, :, 3] - u[:, :, 1])
    if key == "prior":
        velocity = 4 * (u[:, :, 1] - u[:, :, 0])
    if key == "stop":
        velocity.fill(0)
    if key == "reverse":
        velocity = -velocity
    change = b["target"][:, 1, None] - u[:, :, 3]
    speed = np.linalg.norm(velocity, axis=-1)
    gap = np.linalg.norm(change, axis=-1)
    f = np.clip((change * velocity).sum(-1) / (speed**2 + 1), 0, 1.0)
    miss = np.linalg.norm(change - f[..., None] * velocity, axis=-1)
    route = b["reach"][:, 1, :, 0]
    eta = (route - gap).clip(0) / 215 + f + miss / 215 + 0.18 * (miss > 60)
    cost = np.exp(-eta)
    direct = np.exp(-miss / 90)
    vals = [cost, direct, direct * (f > 0), cost * direct, np.minimum(f, 1) * direct]
    for h in [0.25, 0.5, 1.0]:
        loss = np.linalg.norm(change - h * velocity, axis=-1)
        vals.extend([np.exp(-loss / 100), np.tanh((gap - loss) / 120)])
    for measure in [eta, gap / 215, miss / 215]:
        alive = np.where(ok, measure, 99).reshape(len(x), 2, 5)
        best = alive.min(-1).repeat(5, axis=1)
        opp = alive.min(-1)[:, ::-1].repeat(5, axis=1)
        vals.extend([np.tanh(measure - best), np.tanh(measure - opp), measure == best])
    extra = np.stack(vals, -1).astype("f")
    if key == "own":
        extra[..., -9:] = 0
    if key == "cycle":
        extra = extra[row, rotate(ok)]
    return torch.cat([x, tensor(extra)], -1), z, live, hand


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, b = data()
    y = tensor(labels(t, b)[1])
    d = development()[0]
    for s in (*SPLITS, "clean"):
        tr, te = splits(d, t, s)
        tr = tr & b["active"]
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = features(t, b, key)
            p = torch.stack([fit(args, y, (tr, te), key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -2.0e-6 and p.max() <= 1.000002
            np.testing.assert_allclose(p[:, :21].sum(1), 1, atol=2.0e-6)
            invalid = (~args[2] | args[3])[:, :5].cpu().numpy()
            assert not p[:, :20].reshape(-1, 5, 4)[invalid].any()
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
