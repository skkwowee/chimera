"""Iolite. What if the projected shooter dies first?

Each victim already has competing risks across five opposing shooters.
In Gate, before scoring the second and third intervals, multiply each
shooter's death odds against their target by that shooter's estimated
probability of not yet being killed by gunfire. Recompute survival
after the second interval. Keep gradients through both sides. This is
a dependence adjustment, without assumptions of joint consistency.
No actual survival labels enter inference. The negative control
rotates these probabilities across the five opposing slots, including
dead slots. In Net, add a training penalty on squared error in the
side imbalance of delayed untraded deaths. Both combines them. Primary
exploratory comparison is Gate vs Hazard on signed late untraded error
after detecting its disagreement with individual Brier. Development.
"""

import time

import numpy as np
from iolitenet16 import OUT, SEEDS, SPLIT, Duel, F, fit, forecast, load, loss, prepare, read, store, target, torch

MAIN = ("gate", "net", "both")
TEST = ("baseline", "peer", "half", "fixed")


def path(s, k):
    return OUT / f"iolitelife-{s}-{k}-local.npz"


class Gate(Duel):
    kind = "gate"

    def forward(self, x, e):
        p = super().forward(x, e)
        if self.kind in ("net", "baseline"):
            return p
        bins = [p[..., 0]]
        carry = 0
        for j in (1, 2):
            # Opposite team as victims, mapped onto the shooter axis.
            stay = -F.pad(bins[-1], (0, 1)).logsumexp(-1)
            carry = carry + stay
            source = carry.flip(2).unsqueeze(3)
            if self.kind == "peer":
                source = source.roll(1, 4)
            if self.kind == "fixed":
                source = source.detach()
            bins.append(p[..., j] + source * (0.5 if self.kind == "half" else 1.0))
        return torch.cat([torch.stack(bins, -1), p[..., 3:]], -1)


def objective(p, y, _):
    val = loss(p, y, "hazard")
    if Gate.kind not in ("net", "both"):
        return val
    h = F.pad(p[..., :3], (0, 0, 0, 1)).softmax(4)
    wait = h[..., 5, 0] * h[..., 5, 1]
    late = h[..., :5, 2] * wait[..., None]
    trade = (1 - p[..., 5].sigmoid()) * p[..., 8].sigmoid()
    err = (late * (1 - trade) - y[..., 11]).sum((3, 4))
    return val + 0.1 * ((err[:, :, 0] - err[:, :, 1]) ** 2).mean(1).sum()


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (*prepare(z, "squad"), target(z))
    for k in TEST + MAIN:
        Gate.kind = k
        for s in SPLIT if k in MAIN else ("strict",):
            start = time.monotonic()
            q = (
                torch.stack([fit(args, z[s], "long", seed, Gate, objective, forecast) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            if k == "baseline":
                np.testing.assert_array_equal(np.rint(q * 65535), np.rint(read(z, s, "hazard") * 65535))
                print("prior exact", flush=True)
            else:
                store(z, path(s, k), q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
