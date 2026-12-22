"""Bastnasite. Integrate timed lines of fire into each possible gun kill.

Split early gun deaths by opponent and tick into four competing
intervals. For each gun edge score the intervals using projected
unobstructed aim at 0, 16, 32 and 48 ticks and current engagement
features. Reweight its early odds by the sum of the four components,
propagating this through the whole casualty distribution. Compare to
a detached timing forecast trained on the same labels, changing no
other logits or gradients. All inputs stop at impact. Development
spectator clocks only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import time

import numpy as np
import torch
from bastnasitenet16 import (
    EARLY,
    FILE,
    OUT,
    REV,
    SEEDS,
    SPLIT,
    START,
    STEPS,
    WIDTH,
    Exposure,
    K,
    V,
    align,
    development,
    exposure,
    fit,
    indices,
    inputs,
    record,
    splits,
    targets,
    tensor,
    truth,
)

MAIN = ("integrate", "post")
TEST = ("still", "reverse", "other", "mute", "long")
EDGES = np.array([8, 24, 48, 79])


def path(s, k):
    return OUT / f"bastnasiteclock-{s}-{k}-local.npz"


def windows(t, u, key):
    local = exposure(t, u, "learn")
    projected = u["ray"][:, REV][..., 3].copy()
    valid = t["live"][:, V] & t["live"][:, K]
    if key == "still":
        projected[:, :, 1:] = projected[:, :, :1]
    if key == "reverse":
        projected = projected[:, :, ::-1]
    if key == "other":
        peer = indices(t["live"])
        projected = projected[np.arange(len(peer))[:, None], 5 * V + peer[:, K] % 5]
    return np.c_[local, (projected * valid[..., None]).reshape(len(local), 200)].astype("f")


class Clock(Exposure):
    def __init__(self, *args):
        super().__init__(*args)
        self.phase = torch.nn.Parameter(torch.zeros(args[0], WIDTH, 4, device=self.bit.device))
        self.time = tensor(np.log(np.array([0.18, 0.34, 0.27, 0.21], dtype="f")))
        self.scale_time = torch.nn.Parameter(torch.zeros(args[0], 1, 1, 4, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset, adjustment=None):
        known = offset[..., : 1 + 50 * WIDTH]
        out = super().forward(x, e, z, live, op, known)
        n, m = live.shape[:2]
        f = known[..., 1:].reshape(n, m * 50, WIDTH)
        prior = offset[..., 1 + 50 * WIDTH :].reshape(n, m, 50, 4)
        dynamic = prior - prior.mean(-1, keepdim=True)
        raw = self.time + 2 * (f @ self.phase).reshape(n, m, 50, 4) + (1 + 2 * self.scale_time) * dynamic
        if adjustment is not None:
            raw = raw + adjustment
        total = raw.logsumexp(-1).reshape(n, m, 10, 5)
        cond = raw.log_softmax(-1).reshape(n, m, 10, 5, 4)
        if self.key != "post":
            old = out[1]
            delta = total
            end = torch.cat([old[..., :5] + delta, old[..., 5:]], -1)
            correction = end.logsumexp(-1) - old.logsumexp(-1)
            energy = out[0] + (correction * live) @ self.bit.T
            out = (energy, end, *out[2:])
        return out, cond

    def loss(self, output, y, actor, hit, live, op):
        out, cond = output
        base = super().loss(out, y, actor[..., :2], hit, live, op)
        cause = actor[..., 0]
        ix = cause.clamp_max(4) * 4 + actor[..., 2].clamp_max(3)
        chosen = cond.flatten(-2).gather(-1, ix[..., None]).squeeze(-1)
        return base - (chosen * (cause < 5)).sum(2).mean(1).sum()

    def predict(self, output, offset, live, op):
        out, cond = output
        p = super().predict(out, offset, live, op)
        gun = p[..., 1024:1144].reshape(*live.shape, 12)[..., :5]
        q = gun[..., None] * cond.exp()
        return torch.cat([p, q.flatten(2)], 2)


def collect(t, v, p):
    result = record(t, v, p[:, :1475])
    timing = p[:, 1475:].reshape(len(p), 10, 5, 4)
    np.testing.assert_allclose(timing.sum(3), result["gun"], atol=1e-6)
    result["time"] = timing
    return result


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(FILE) as f:
        t = align(dict(f))
    with np.load(START) as f:
        u = dict(f)
    with np.load(EARLY) as f:
        h = dict(f)
    for data in (u, h):
        np.testing.assert_array_equal(data["e"], t["e"])
    d = development()[0]
    v = truth(t, u)
    onset = targets(t, h, True)[..., 0]
    y = np.c_[v["index"], t["won"]]
    pairs = np.searchsorted([48, 128], u["duel"][:, REV])
    interval = np.searchsorted(EDGES, t["dt"])
    target = (
        tensor(y),
        tensor(np.stack([v["who"], onset, interval], -1)),
        tensor(np.stack([pairs, v["lag"], v["both"]], -1)),
    )
    for s in SPLIT:
        split = splits(d, t, s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            flags = windows(t, u, key)
            prior = tensor(np.concatenate([u[s], np.broadcast_to(flags, (len(split[0]), *flags.shape))], 2))
            args = inputs(t, u, u["info"], "nosound" if key == "mute" else "learn")
            steps = STEPS * (2 if key == "long" else 1)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, Clock, steps) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(y), 1675) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            np.savez(path(s, key), **collect(t, v, p))
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
