"""Nectar. Does explicit loss of opportunity help late shot forecasts?

Use competing hazards for first own shot, dying before firing, round
ending before firing and staying at risk. For a death on the final tick
use death. Count same-tick discharges as shots. Integrate all exits
and remaining silence into the original no-shot probability. Actual
round length and death ticks enter training and assessment only.

Hazard uses the same shot clock without explicit exits. Opaque keeps
the extra paths but gives no supervision on exit time or type. Compare
Risk against Hazard on strict quiet binary Brier for firing first in
+64..192 ticks. Other scores exploratory.
"""

import numpy as np
import torch
from nectarnet16 import DEVICE, ENDS, OUT, Sequence, run, task, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("risk", "hazard")
TEST = ("opaque", "quiet")


def path(s, key):
    return OUT / f"nectarrisk-{s}-{key}-local.npz"


def augmented(z, v, t):
    win, actor, hit = task(z, v, t)
    end = z["remaining"][:, None]
    death = t["dead"]
    active = z["active"][:, None] & z["live"]
    shot = t["phase"] < 5
    assert not (active & shot & (t["first"] > end)).any()
    assert not (active & (death <= 192) & (death > end)).any()
    phase = np.searchsorted(ENDS, np.minimum(death, end), side="right")
    code = np.where(phase < 5, phase + 5 * (end < death), 10)
    return win, actor, torch.stack([hit, tensor(code)], -1)


class Risk(Sequence):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.exit = nn.Parameter(torch.randn(n, 24, 10, device=DEVICE) * 0.07)
        self.delay = nn.Parameter(torch.zeros(n, 1, 1, 5, 2, device=DEVICE))

    def timing(self, clock, a):
        n, m = clock.shape[:2]
        stop = (a @ self.exit).view(n, m, 10, 5, 2) + 5 * self.delay - 4.0
        if self.key == "hazard":
            stop = stop * 0 - 1.0e4
        kernel = F.pad(torch.cat([clock[..., :5, None], stop], -1), (0, 1)).log_softmax(-1)
        live = F.pad(kernel[..., 3].cumsum(-1), (1, 0))
        part = live[..., :5, None] + kernel[..., :3]
        other = torch.cat([part[..., 1:].transpose(-1, -2).flatten(-2), live[..., 5:]], -1)
        null = other.logsumexp(-1, keepdim=True)
        return torch.cat([part[..., 0], null], -1), other - null

    def loss(self, out, y, actor, hit, live, op):
        code, reason = hit.unbind(-1)
        base = super().loss(out, y, actor, code, live, op)
        if self.key in ("hazard", "opaque"):
            return base
        loss = -out[-2].gather(-1, reason[..., None]).squeeze(-1)
        return base + (loss * ((code == 155) & live)).sum(2).mean(1).sum()


if __name__ == "__main__":
    run(MAIN, TEST, path, Risk, make_task=augmented)
