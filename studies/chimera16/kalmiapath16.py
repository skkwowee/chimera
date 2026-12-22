"""Kalmia. Can pricing the round first improve the next-defuser forecast?

For a postplant CT win the bomb was defused. Model T win directly,
then distribute each side's probability over compatible paths. If Ts
win they allow either no touch or a failed attempt. If CTs win the first
attempt either finishes or another attempt succeeds. Learn a shared
distribution over CT and time for both branches. The T probability
implied by the path law must match the network's win estimate.

Deadline also penalizes implausible CT arrivals, slow routes and short
time to finish a five or ten second hold. The additive penalties are
soft and trainable features still include the clock. Late kit pickups
are possible. Compare also to a two-stage forecast of whether anyone
attempts followed by which CT, time and outcome. No actual future event
changes a held forecast. Development only. Primary strict summed Brier
over all paths, Deadline versus Winner.
"""

import time

import numpy as np
import torch
from gapfresh16 import rotate
from kalmianet16 import OUT, SEEDS, SPLITS, Hold, cohort, data, fit, inputs, tensor
from torch.nn import functional as F

MAIN = ("winner", "deadline", "hazard")
TEST = ("bare", "fast", "without", "swapped", "old", "quiet", "wrong", "solo", "team")


def path(s, key):
    return OUT / f"kalmiapath-{s}-{key}-local.npz"


def penalties(z, key):
    x = z["x"][:, 1, 5:]
    old = z["x"][:, 0, 5:]
    point = z["bomb"][:, None, :]
    now = np.linalg.norm(x[:, :, :3] - point, axis=2)
    prior = np.linalg.norm(old[:, :, :3] - point, axis=2)
    shift = ((prior - now) / 62.5).clip(-1, 1)
    kit = z["kit"][:, 5:]
    route = z["route"][:, 5:]
    if key == "swapped":
        idx = rotate(z["live"])[:, 5:] - 5
        route, kit, shift = (u[np.arange(len(x))[:, None], idx] for u in (route, kit, shift))
    if key == "without":
        shift = np.zeros_like(shift)
    if key == "fast":
        route = now
    arrival = np.maximum(0, (route - 72) / 240 - 0.20 * shift)
    low = np.array([0.0, 2.0, 6.0])
    high = np.array([2.0, 6.0, 40.0])
    budget = 40 - z["age"][:, None, None] / 64
    reach = arrival[:, :, None]
    duration = np.where(kit, 5.0, 10.0)[:, :, None]
    earliest = np.maximum(low, reach)
    close = (reach - high).clip(0, 3) * 2.5
    expire = (earliest - budget).clip(0, 3) * 3
    finish = (earliest + duration - budget).clip(0, 7)
    later = (earliest + 5.1 - budget).clip(0, 5)
    cost = np.stack([finish, later, np.zeros_like(finish)], 3) + np.maximum(close, expire)[..., None]
    if key == "bare":
        cost = np.repeat(np.maximum(close, expire)[..., None], 3, 3)
    if key in ("winner", "hazard"):
        cost.fill(0)
    return np.c_[np.zeros(len(x)), -cost.reshape(len(x), 45)].astype("f")


class Branch(Hold):
    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        actor = a.view(n, m, 10, 24)
        scene = actor[:, :, :5].sum(2) @ self.merge_t + actor[:, :, 5:].sum(2) @ self.merge_ct + z @ self.state
        u = actor[:, :, 5:] + F.silu(scene)[:, :, None]
        raw = (u.flatten(1, 2) @ self.read).view(n, m, 5, 3, 4)
        valid = live[:, :, 5:, None, None]
        baseline = raw[..., :1] + raw[..., 1:] + 5 * self.bias
        logits = (baseline + offset[..., 1:].view(n, m, 5, 3, 3)).masked_fill(~valid, -1.0e4)
        value = core[2]
        if self.key == "hazard":
            # Independent attempt rate from a shared game-state projection.
            p = raw[..., 0].masked_fill(~valid.squeeze(-1), -1.0e4)
            score = torch.logsumexp(p.flatten(2), -1) - 3.3
            event = logits.flatten(2).log_softmax(-1) + F.logsigmoid(score)[..., None]
            joint = torch.cat([event, F.logsigmoid(-score)[..., None]], 2)
        else:
            ct = logits[..., :2].flatten(2).log_softmax(-1) + F.logsigmoid(-value)[..., None]
            ts = F.pad(logits[..., 2].flatten(2) - 3.6, (0, 1)).log_softmax(-1) + F.logsigmoid(value)[..., None]
            raw = torch.cat([ct.view(n, m, 15, 2), ts[..., :-1, None]], 3)
            joint = torch.cat([raw.flatten(2), ts[..., -1:]], 2)
        return joint, core[1][..., :5], value


def run(models, tests, dest, model, make=inputs):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = data()
    use = cohort(z)
    task = tuple(tensor(z[k]) for k in ("win", "targets", "code"))
    for s in SPLITS:
        for key in models + (tests if s == "strict" else ()):
            start = time.monotonic()
            train = use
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
            assert pred.shape == (len(i), 97) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :45].reshape(-1, 5, 3, 3)
            assert not p[~z["live"][i, 5:]].any()
            np.testing.assert_allclose(pred[:, :46].sum(1), 1, atol=2.0e-6)
            if key != "hazard":
                np.testing.assert_allclose(pred[:, 96], 1 - p[:, :, :, :2].sum((1, 2, 3)), atol=1.0e-6)
            np.savez(dest(s, key), idx=i, r=z["r"][i], tick=z["tick"][i], pred=pred)
            print(s, key, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Branch)
