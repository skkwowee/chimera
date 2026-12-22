"""Yarrowbay. Test personal time and listener cues on Xylia.

Train on the original quarter-second labels. Compare specific listener
channels with teammate swaps, team broadcasts, older event bins, removal
of all six player-event bins and removing only emitted shots and steps.
This is spectator information. Position, aggregate context and the pair
damage history remain available. Assess transfer to fine event timing
only after freezing all forecasts.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from history16 import OUT, development
from xylianet16 import SEEDS, data, fit, inputs, labels, splits, tensor
from xyliareact16 import LABEL, Reaction, cue, target

TEST = ("wrong", "team", "old", "nostep", "nogun", "noemit", "nobins")


def path(s, key):
    return OUT / f"yarrowbaycoarse-{s}-{key}-local.npz"


def adjust(t, key):
    if key not in ("noemit", "nobins"):
        return t
    sig = t["signal"].copy()
    sig[..., : 2 if key == "noemit" else 6] = 0
    return dict(t, signal=sig)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, u, b, route, h = data()
    d = development()[0]
    with np.load(LABEL) as f:
        v = dict(f)
    np.testing.assert_array_equal(v["e"], t["e"])
    allowed = cue(t)
    np.testing.assert_array_equal(v["ok"], allowed)
    y, a, hit = labels(t, b, h)
    truth = y, torch.cat([a, tensor(np.stack([target(v), v["turn"], v["fate"]], -1))], -1), hit
    for s in ("strict",):
        split = splits(d, t, s)
        prior = tensor(u[s])
        shift = torch.cat([prior, tensor(allowed).expand(len(prior), -1, -1)], -1)
        for key in TEST:
            now = time.monotonic()
            args = inputs(adjust(t, key), u, b, route, key)
            p = (
                torch.stack([fit(args, truth, shift, split, key, seed, model_type=Reaction) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(t["r"]), 941) and np.isfinite(p).all()
            extra = p[:, 541:].reshape(-1, 10, 40)
            for i, j in ((0, 31), (31, 35), (35, 40)):
                np.testing.assert_allclose(extra[:, :, i:j].sum(-1), t["live"], atol=2.0e-6)
            assert not extra[:, :, :30].reshape(len(p), 50, 6)[~allowed].any()
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
