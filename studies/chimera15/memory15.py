"""Augment player histories with earlier team summaries from the same round."""

import pandas as pd
import torch
from sequence15 import run
from swing15 import OUT

KEYS = ["series", "demo", "round", "seconds"]
CHANNELS = [6, 10, 11, 12, 18, 31, 33]


def lag_index(d, seconds):
    assert seconds > 0 and seconds % 5 == 0
    index = pd.MultiIndex.from_frame(d[KEYS])
    assert index.is_unique
    earlier = d[KEYS].copy()
    earlier["seconds"] -= seconds
    return index.get_indexer(pd.MultiIndex.from_frame(earlier))


def context(d, x, mode):
    # Only the oldest snapshot in each preceding window is used.
    first = x[:, 0].reshape(len(x), 2, 5, -1)
    alive = first[..., 14:15] > 0
    count = alive.sum(2)
    grouped = (first[..., CHANNELS] * alive).sum(2) / count.clamp_min(1)
    state = torch.cat([count / 5, grouped], -1)
    if mode == "zero":
        return torch.zeros_like(state)
    if mode == "start":
        indices = d.groupby(KEYS[:3]).seconds.transform("idxmin").to_numpy()
        assert (d.seconds.to_numpy()[indices] <= d.seconds.to_numpy()).all()
        return state[torch.tensor(indices, device=x.device)]
    spans = {"five": [5], "fifteen": [15], "average": [5, 10, 15, 20], "current": [0]}[mode]
    total = torch.zeros_like(state)
    n = torch.zeros_like(count)
    for seconds in spans:
        if seconds == 0:
            return state
        idx = torch.tensor(lag_index(d, seconds), device=x.device)
        available = (idx >= 0)[:, None, None]
        total += state[idx.clamp_min(0)] * available
        n = n + available
    return total / n.clamp_min(1)


def transform(inputs, mode):
    c, x, alive = inputs
    d = pd.read_csv(OUT / "rows.csv")
    assert len(d) == len(x) and d.index.equals(pd.RangeIndex(len(x)))
    state = context(d, x, mode)
    extra = torch.cat([state, state.flip(1)], -1).repeat_interleave(5, 1)
    return c, torch.cat([x, extra[:, None] * x[..., 14:15]], -1), alive


def check():
    d = pd.DataFrame([[1, "a", 1, 20], [1, "a", 2, 15], [1, "a", 1, 10], [1, "a", 1, 15]], columns=KEYS)
    assert lag_index(d, 5).tolist() == [3, -1, -1, 2]
    x = torch.randn(4, 17, 10, 76)
    x[..., 14] = 1
    for mode in ["start", "five", "fifteen", "average", "current"]:
        a = context(d, x, mode)
        b = x.clone()
        b[:2] = 200
        torch.testing.assert_close(context(d, b, mode)[2:], a[2:])
    print("Round and timestamp checks passed", flush=True)


if __name__ == "__main__":
    check()
    run(
        [(17, True, 1, m) for m in ["zero", "current", "five", "fifteen", "average", "start"]],
        seeds=(315, 415, 515),
        prefix="memory",
        table="memory",
        transform=transform,
    )
