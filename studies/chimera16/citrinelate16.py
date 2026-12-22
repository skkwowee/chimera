"""Citrine. Who sees first with one second before any shot or damage?

The clean event is Beryl Late. First unique view at +64..96 ticks
and no gun discharge or opposing firearm damage anywhere through +63.
Joint crosses all 136 Citrine outcomes with a binary wait estimate
conditioned on the observer, time bin and outcome. Shared uses the
same wait probability throughout. Sum over future paths. Direct fits
clean paths alone with a single softmax, retaining the auxiliary
winner loss. Use only current information, including for exposures
where someone will fire next tick. Compare Joint vs Direct on the
six-class Brier for clean first observers. Speaker identities unknown.
"""

import time

import numpy as np
import torch
from citrinenet16 import DEVICE, OUT, SEEDS, SPLITS, Race, dense, features, fit, labels, load, tensor
from torch import nn

MAIN = ("joint", "shared", "direct", "motion", "wrong")
TEST = ("prior", "rotate", "timing", "step", "gun")


def path(s, key):
    return OUT / f"citrinelate-{s}-{key}-local.npz"


class Quiet(Race):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.actor = nn.Parameter(torch.randn(n, 48, 3, device=DEVICE) * 0.03)
        self.team = nn.Parameter(torch.randn(n, 48, 1, device=DEVICE) * 0.03)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, 3, 9, device=DEVICE))
        self.mean = nn.Parameter(torch.zeros(n, 1, 1, device=DEVICE))

    def forward(self, x, live):
        law, win = super().forward(x, live)
        n, m = x.shape[:2]
        local = torch.nn.functional.silu(x.flatten(1, 2) @ self.state)
        view = local.view(n, m, 5, 48)
        base = ((view * live[..., None]).sum(2) / live.sum(2, keepdim=True)) @ self.team + 3 * self.mean
        fixed = (local @ self.actor).view(n, m, 5, 3, 1) + 5 * self.shift
        adjust = torch.nn.functional.pad(fixed.flatten(2), (0, 1))
        logit = base + adjust * (self.key != "shared")
        penalty = torch.stack([torch.zeros_like(logit), logit], -1).log_softmax(-1)
        return (law[..., None] + penalty).flatten(2), win


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    code = labels(z)[0]
    live = dense(z, np.ones(len(z["g"]), bool))
    y = tensor(z["win"].astype("f"))
    late = z["target_late"]
    assert np.array_equal(late, (code < 135) & (code // 9 % 3 == 2) & z["wait"])
    for s, cases in [(k, MAIN) for k in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in cases:
            now = time.monotonic()
            direct = key == "direct"
            model = Race if direct else Quiet
            target = tensor(np.where(late, code, 135) if direct else 2 * code + z["wait"])
            x = tensor(features(z, key))
            pred = (
                torch.stack([fit(x, tensor(live), y, target, split, key, seed, model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0
            np.testing.assert_allclose(pred[:, :-1].sum(1), 1.0, atol=2.0e-6)
            np.savez(path(s, key), r=z["r"], tick=z["tick"], side=z["side"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
