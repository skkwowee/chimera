"""Feldspar. Predict how long gun activity stays quiet, then the first hit.

Use the earlier of any gun discharge and opposing gun HP anywhere
after the pause, including the first hit itself. Clock bins 1..31,
32..63 and 64 or more. The last bin includes no event before round
end. Predict the first damage pair by 2.5s as before but stratify
participant, direction and fate by this activity clock. Null pairs
retain the activity bin for training. Compare against a direct
classifier collapsing all early actions and all nulls to one null
and training only on the responses with >=.5s warning. No future
filters on held rows. Primary strict participant Brier at .5 seconds.
"""

import time

import numpy as np
import torch
from feldsparnet16 import DEVICE, OUT, SEEDS, SPLITS, dense, features, fit, load, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("timer", "direct", "parallel", "motion", "basic")
TEST = ("wrong", "team", "backward", "prior", "solo", "late", "peer", "step", "gun")


def path(s, key):
    return OUT / f"feldspartimer-{s}-{key}-local.npz"


class Race(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (k / a**0.5))

        self.key = key
        self.state = w(width, 48)
        self.join = w(96, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.head = w(32, 45, 0.3)
        self.win = w(32, 1, 0.15)
        self.raw = nn.Parameter(torch.zeros(n, 1, 45, device=DEVICE))
        self.cost = tensor(np.array([-1.7, -1.6, -2.5], "f"))
        self.clock = w(32, 3, 0.3)
        self.last = tensor(np.log(np.array([0.42, 0.07, 0.01, 0.16, 0.09, 0.25], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]
        keep = live[..., None]

        def pool(a):
            return (a * keep).sum(2) / keep.sum(2).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.state).view(n, m, 5, 48)
        other = pool(a)[:, :, None].expand_as(a)
        h = F.silu(torch.cat([a, other * (self.key != "solo")], -1).flatten(1, 2) @ self.join + self.bias)
        win = (pool(h.view(n, m, 5, 32)) @ self.win).squeeze(-1)
        raw = (h @ self.head + 4 * self.raw).view(n, m, 5, 3, 15)
        first = (raw[..., 0] + self.cost).masked_fill(~live[..., None], -1.0e4)
        later = raw[..., 1:]
        if self.key == "parallel":
            later = later.mean(3, keepdim=True).expand_as(later)
        direction = later[..., :2]
        fate = later[..., 2:].view(n, m, 5, 3, 2, 6) + self.last
        if self.key == "direct":
            full = first[..., None, None] + direction[..., None] + fate - 1.0
            full[:, :, :, 0] = -1e4
            return F.pad(full.flatten(2), (0, 3), value=-1e4).scatter(
                -1, torch.full_like(win[..., None], 182, dtype=torch.long), 0.0
            ).log_softmax(-1), win
        clock = (pool(h.view(n, m, 5, 32)) @ self.clock).log_softmax(-1)
        score = F.pad(first.transpose(2, 3), (0, 1)).log_softmax(-1) + clock[..., None]
        start = score[..., :5].transpose(2, 3)
        law = start[..., None, None] + direction.log_softmax(-1)[..., None] + fate.log_softmax(-1)
        return torch.cat([law.flatten(2), score[..., 5]], -1), win


def recode(z):
    w = np.searchsorted([31, 63], z["lead"])
    c = z["code"]
    return np.where(c < 180, c // 36 * 36 + w * 12 + c % 12, 180 + w)


def run(models=MAIN, tests=TEST, model=Race, dest=path, build=features):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    raw = recode(z)
    live = dense(z, np.ones(len(z["g"]), bool))
    y = tensor(z["win"].astype("f"))
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            now = time.monotonic()
            x = tensor(build(z, key))
            code = np.where((raw >= 180) | (z["lead"] < 32), 182, raw) if key == "direct" else raw
            pred = (
                torch.stack(
                    [
                        fit(x, tensor(live), y, tensor(code), split, key, seed, tensor(z["offset_" + s]), model)
                        for seed in SEEDS
                    ]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :183].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :180].reshape(-1, 5, 36)[~live].any()
            np.savez(dest(s, key), r=z["r"], tick=z["tick"], side=z["side"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
