"""Lavender. Does a CT start with enemies alive, tap or finish?

Observe at Kalmia development clocks, never after the prediction.
Choose the next CT to start a defuse, the two or six second window
or later, whether any T still lives at that future tick, and one
of five endings. The same press finishes, a short or long failure
precedes CT victory, or a short or long failure precedes a T win.
Short means at most 64 consecutive flagged ticks. Death can end the
flag. Successful holds cannot be short. Include no start separately.

Primary strict summed Brier over all 151 states on active postplant
gun kills without a current defuse. Condition compares with Parallel.
Both predict the round first, then the player and time, then whether
the start is contested. Only Condition uses the contested indicator
inside its outcome model. It sums over both possibilities at test.
Joint learns all paths jointly within the same two winner branches.
Do not infer deliberate fakes, calls or awareness from the labels.
"""

import time

import numpy as np
import torch
from kalmianet16 import DEVICE, OUT, SEEDS, SPLITS, Hold, cohort, data, fit, inputs, tensor
from kalmiapath16 import penalties
from torch import nn
from torch.nn import functional as F

MAIN = ("condition", "parallel", "joint")
TEST = ("quiet", "peer", "old", "team", "wrong", "still", "kit", "line", "solo", "kills", "local")


def path(s, key):
    return OUT / f"lavendernet-{s}-{key}-local.npz"


def label(z):
    enter = z["code"] < 45
    brief = z["hold"] <= 64
    assert not (z["finish"] & brief).any()
    assert not (cohort(z) & ~enter & (z["win"] == 0)).any()
    result = np.where(z["finish"], 0, 1 + 2 * z["win"] + (~brief))
    return np.where(enter, 10 * (z["code"] // 3) + 5 * z["contested"] + result, 150)


class Attempts(Hold):
    width = 5

    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.projection = nn.Parameter(torch.randn(n, 24, 27, device=DEVICE) * 0.085)
        self.offset = nn.Parameter(torch.zeros(n, 1, 1, 3, 9, device=DEVICE))
        self.under = nn.Parameter(torch.zeros(n, 1, 1, 1, 5, device=DEVICE))
        self.end_bias = tensor(np.array([0.0, -2, -2, -0.2, -1.2], "f"))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        actor = a.view(n, m, 10, 24)
        scene = actor[:, :, :5].sum(2) @ self.merge_t + actor[:, :, 5:].sum(2) @ self.merge_ct + z @ self.state
        u = actor[:, :, 5:] + F.silu(scene)[:, :, None]
        raw = (u.flatten(1, 2) @ self.projection).view(n, m, 5, 3, 9) + 4 * self.offset
        valid = live[:, :, 5:, None, None]
        price = offset[..., 1:].view(n, m, 5, 3, 3)
        start = raw[..., :2] + price[..., [0, 2]]
        start = start.masked_fill(~valid, -1.0e4)
        pressure = raw[..., 2:4]
        under = self.under * 8 * (self.key != "parallel")
        fate = raw[..., 4:] + self.end_bias
        end = torch.stack([fate, fate + under], -2)
        value = core[2]
        if self.key == "joint":
            press = torch.stack([-0.5 * pressure, 0.5 * pressure], -2)
            gate = start.unsqueeze(-2) + press
            ct = (gate[..., :1] + end[..., :3]).flatten(2).log_softmax(-1) + F.logsigmoid(-value)[..., None]
            no = (
                F.pad((gate[..., 1:] + end[..., 3:]).flatten(2) - 4, (0, 1)).log_softmax(-1)
                + F.logsigmoid(value)[..., None]
            )
            law = torch.cat([ct.view(n, m, 15, 2, 3), no[..., :-1].reshape(n, m, 15, 2, 2)], -1)
            q = torch.cat([law.flatten(2), no[..., -1:]], 2)
        else:
            starter = start[..., 0].flatten(2).log_softmax(-1) + F.logsigmoid(-value)[..., None]
            tap = F.pad(start[..., 1].flatten(2) - 3.9, (0, 1)).log_softmax(-1) + F.logsigmoid(value)[..., None]
            contest = torch.stack([F.logsigmoid(-pressure), F.logsigmoid(pressure)], -2)
            gate = contest.flatten(2, 3) + torch.stack([starter, tap[..., :-1]], -1).unsqueeze(-2)
            ct = gate[..., :1] + end[..., :3].log_softmax(-1).flatten(2, 3)
            ts = gate[..., 1:] + end[..., 3:].log_softmax(-1).flatten(2, 3)
            q = torch.cat([torch.cat([ct, ts], -1).flatten(2), tap[..., -1:]], 2)
        return q, core[1][..., : self.width], value


def run(models, tests, dest, model, make=inputs, auxiliary=None):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
    use = cohort(z)
    if auxiliary is not None:
        z["targets"] = np.concatenate([z["targets"], auxiliary(z)], 2)
    z["code"] = label(z)
    task = tuple(tensor(z[k]) for k in ("win", "targets", "code"))
    for s in SPLITS:
        for key in models + (tests if s == "strict" else ()):
            start = time.monotonic()
            train = use & z["active"] if key == "kills" else use
            tr = z["train_" + s].T & train
            te = z["test_" + s].T & use
            assert not (tr & te).any() and te.sum(0).max() == 1 and tr.any(1).all()
            prior = tensor(penalties(z, key))[None].expand(len(tr), -1, -1)
            args = make(z, key)
            pred = (
                torch.stack([fit(args, task, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 152 + 10 * model.width) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :150].reshape(-1, 5, 3, 2, 5)
            assert not p[~z["live"][i, 5:]].any()
            np.testing.assert_allclose(pred[:, :151].sum(1), 1, atol=2.0e-6)
            np.testing.assert_allclose(pred[:, -1], 1 - p[..., :3].sum((1, 2, 3, 4)), atol=1.0e-6)
            np.savez(dest(s, key), idx=i, r=z["r"][i], tick=z["tick"][i], pred=pred)
            print(s, key, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Attempts)
