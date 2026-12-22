"""Feldspar. Forecast an ordered wound and response before either happens.

Joint loss over first wound on this side followed by helper and fate
or no helper, plus no unique incoming wound. The network sees all
living ordered friendly links, including those never involved. Chain
models who takes damage, who answers, then conversion and survival.
Direct normalizes all 156 states together with identical inputs and
capacity. Only drops the distinction between no wound and no response.
Primary strict joint Brier on the 150 helper states plus null, Chain
versus Direct. No actual future wound is supplied for prediction.

Place keeps relative movement and orientation. Static adds current
access summaries and past overlap fractions but omits changing aim
and projections. Shuffle rotates only geometric features among
possible helpers. No effect with just one helper. Wrong, Prior, Team
and Motion affect anonymous estimates for both endpoints of a link.
"""

import time

import numpy as np
import torch
from citrinenet16 import DEVICE, SEEDS, SPLITS, tensor
from citrinenet16 import features as body
from dolomitenet16 import fit
from feldsparpair16 import OUT, load
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "direct", "place", "motion", "static")
TEST = ("wrong", "prior", "team", "reverse", "mirror", "shuffle", "solo", "only", "none")


def path(s, k):
    return OUT / f"feldsparhelp-{s}-{k}-local.npz"


def features(z, key):
    g, u, v = z["group"], z["u"], z["v"]
    a = body(z, key)
    # Compact participant state. Include all 20 personal report columns.
    cols = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 24, 26, 30, 31, 32, 33, 34, 35, 36, 39, 40, 41, 42] + list(
        range(48, 68)
    )
    x = a[g, u][:, cols]
    y = a[g, v][:, cols]
    fixed = z["extra"] * (key not in ("place", "none"))
    move = z["mirror" if key == "mirror" else "drift"]
    travel = z["back" if key == "reverse" else "ahead"]
    geom = np.c_[z["basic"] * (key != "none"), fixed, np.c_[move, travel] * (key not in ("place", "static", "none"))]
    if key == "shuffle":
        _, start, count = np.unique(5 * g + u, return_index=True, return_counts=True)
        p = np.arange(len(g)) + 1
        p[start + count - 1] = start
        assert (g[p] == g).all() and (u[p] == u).all()
        geom = geom[p]
    t = np.c_[x, y, geom]
    out = np.zeros((len(z["r"]), 25, t.shape[1]), "f")
    out[g, u * 5 + v] = t
    return out


class Relay(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (k / a**0.5))

        self.key = key
        self.state = w(width, 24)
        self.join = w(48, 16)
        self.head = w(16, 8, 0.3)
        self.win = w(16, 1, 0.1)
        self.raw = nn.Parameter(torch.zeros(n, 1, 8, device=DEVICE))
        self.prior = tensor(np.log(np.array([0.26, 0.14, 0.16, 0.015, 0.40, 0.025], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]
        mask = live.view(n, m, 5, 5)
        keep = mask[..., None]

        def pool(a):
            return (a * keep).sum(3) / keep.sum(3).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.state).view(n, m, 5, 5, 24)
        ctx = pool(a).unsqueeze(3).expand_as(a)
        h = F.silu(torch.cat([a, ctx * (self.key != "solo")], -1).flatten(1, 3) @ self.join)
        win = (
            (h.view(n, m, 25, 16) * live[..., None]).sum(2) / live.sum(2, keepdim=True).clamp_min(1) @ self.win
        ).squeeze(-1)
        raw = (h @ self.head + 4 * self.raw).view(n, m, 5, 5, 8)
        victim = (pool(raw)[..., 0] - 2.7).masked_fill(~mask.any(-1), -1e4)
        helper = (raw[..., 1] - 2.4).masked_fill(~mask, -1e4)
        result = raw[..., 2:] + self.prior
        if self.key in ("direct", "only"):
            law = victim[..., None, None] + helper[..., None] + result
            hold = victim if self.key == "direct" else victim * 0 - 1e4
            return F.pad(torch.cat([law.flatten(2), hold], -1), (0, 1)).log_softmax(-1), win
        first = F.pad(victim, (0, 1)).log_softmax(-1)
        second = F.pad(helper, (0, 1)).log_softmax(-1) + first[:, :, :5, None]
        law = second[..., :5, None] + result.log_softmax(-1)
        return torch.cat([law.flatten(2), second[..., 5], first[:, :, 5:]], -1), win


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    live = np.zeros((len(z["r"]), 25), bool)
    live[z["group"], 5 * z["u"] + z["v"]] = True
    code = np.where(z["case"] < 150, z["case"], 150 + z["victim"])
    y = tensor(z["win"].astype("f"))
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            now = time.monotonic()
            x = tensor(features(z, key))
            c = tensor(np.where(code >= 150, 155, code) if key == "only" else code)
            pred = (
                torch.stack(
                    [fit(x, tensor(live), y, c, split, key, seed, tensor(z["offset_" + s]), Relay) for seed in SEEDS]
                )
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :156].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :150].reshape(-1, 25, 6)[~live].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], side=z["side"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
