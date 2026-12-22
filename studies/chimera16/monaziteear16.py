"""Monazite. Do coarse sound bearings help anticipate a gun death?

Replace Salal's two estimated anonymous sound channels at four
times with relative bearings in two 16-tick periods for each channel.
Use the preceding position sample at the end of each 8-tick bin
and pre-impact heading at the injury. Suppress the channel wherever
Salal found no unambiguous sound. Keep one unit of mass per occupied
bin, averaged over plausible emitters. Angles are estimates. Neither
this nor any opponent feature belongs in player advice.

Fit each variant for twice Bastnasite's original update budget.
Use the archived long model for the raw sound baseline. All variants
share the same width, initialization, mini-batches and labels. Only
development clocks, all ten players.
"""

import time

import numpy as np
from bastnasiteclock16 import (
    EARLY,
    EDGES,
    FILE,
    OUT,
    REV,
    SEEDS,
    SPLIT,
    START,
    STEPS,
    Clock,
    K,
    V,
    align,
    collect,
    development,
    fit,
    indices,
    inputs,
    splits,
    targets,
    tensor,
    torch,
    truth,
    windows,
)

TEST = ("bearing", "silence", "ear", "flip", "feet", "shots")


def path(s, k):
    return OUT / f"monaziteear-{s}-{k}-local.npz"


def bearings(t):
    x = t["pos"][:, :, [3, 3, 4, 5]]
    sig = t["signal"][:, :, 2:]
    # Direction at the end of each interval relative to current gaze.
    # The oldest interval has only a -16 pose available here.
    xy = x[:, :, :, :2]
    diff = xy[:, K] - xy[:, V]
    a = np.arctan2(diff[..., 1], diff[..., 0]) - np.deg2rad(x[:, V, -1, 3, None])
    unit = np.stack([np.cos(a), np.sin(a)], -1)
    distance = np.linalg.norm(x[:, K, :, :3] - x[:, V, :, :3], axis=-1)
    emit = sig[:, K, :, 0:2][..., ::-1] > 0
    audible = (distance[..., None] <= np.array([1100, 2000])) & emit
    fired = sig[:, V, :, 4:] > 0
    w = (audible & fired).reshape(len(x), 10, 5, 4, 2)
    u = unit.reshape(len(x), 10, 5, 4, 1, 2)
    mean = (w[..., None] * u).sum(2) / w.sum(2)[..., None].clip(1)
    print("bearing matches", w.any(2).sum(), "of", sig[..., 4:].sum(), flush=True)
    return mean.reshape(len(x), 10, 2, 2, 2, 2).sum(3).astype("f")


def adjust(t, state, key):
    b = state.copy()
    if key == "ear":
        b = b[np.arange(len(b))[:, None], indices(t["live"])]
    if key == "silence":
        b.fill(0)
    if key == "flip":
        b = -b
    if key == "feet":
        b[:, :, :, 1] = 0
    if key == "shots":
        b[:, :, :, 0] = 0
    if key == "reverse":
        b = b[:, :, ::-1]
    sig = t["signal"].copy()
    sig[:, :, 2:, 4:] = b.reshape(len(b), 10, 4, 2)
    return dict(t, signal=sig)


def design(t, u, state, k):
    data = adjust(t, state, k)
    return inputs(data, u, u["info"], "learn"), windows(t, u, "learn"), 2 * STEPS


class FoldPrior:
    """Share the large through-clock features across all outer folds.

    Preserve the fold-specific baseline. Gather only the requested
    player clocks before concatenation, avoiding a full fold by clock
    by feature copy in both host and device memory.
    """

    def __init__(self, baseline, flags):
        self.baseline = tensor(baseline)
        self.flags = tensor(flags)
        assert self.baseline.shape[1] == len(self.flags)
        assert self.flags.dtype == self.baseline.dtype

    def __getitem__(self, index):
        _, rows = index
        return torch.cat([self.baseline[index], self.flags[rows]], dim=-1)


def run(where, models, setup, design, model=Clock, summarize=collect, auxiliary=None, width=1675, prior_factory=None):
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
    if auxiliary is not None:
        target = (target[0], torch.cat([target[1], tensor(auxiliary(t))], -1), target[2])
    state = setup(t)
    for s in SPLIT:
        split = splits(d, t, s)
        for key in models(s):
            ts = time.monotonic()
            args, flags, steps = design(t, u, state, key)
            prior = FoldPrior(u[s], flags)
            if prior_factory is not None:
                prior = prior_factory(prior, state, split, s, key)
            p = (
                torch.stack([fit(args, target, prior, split, key, seed, model, steps) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert p.shape == (len(y), width) and np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :1024].sum(1), 1, atol=3.0e-6)
            assert not p[:, 1174:1474].reshape(-1, 3, 50, 2).sum((1, 3))[~args[4].cpu().numpy()].any()
            np.savez(where(s, key), **summarize(t, v, p))
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(path, lambda s: TEST if s == "strict" else (), bearings, design)
