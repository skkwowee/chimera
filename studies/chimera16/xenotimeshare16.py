"""Xenotime. Share directed hazards between attacker and target.

Assume the same intrinsic score for A hurting B regardless of
whose next interaction we forecast. Competing opponents and time
at risk still differ for A and B. Fate logits are also shared
for that directed event. Use one of the two direction channels
of the identical initialized network, dropping the other. This
does not imply simultaneous first events. Quiet, Peer and Teamcue
alter the parent history and omit the extra response terms.
"""

import torch
from torch.nn import functional as F
from xenotimenet16 import OUT, REV, Reaction, inputs, run, tensor

MAIN = ("shared",)
TEST = ("quiet", "peer", "teamcue")


def path(s, key):
    return OUT / f"xenotimeshare-{s}-{key}-local.npz"


def build(z, key):
    a, e, *rest = inputs(z, key)
    if key in TEST:
        e[..., -16:] = 0
    return a, e, *rest


class Shared(Reaction):
    def __init__(self, *args):
        super().__init__(*args)
        self.reverse = tensor(REV)

    def event(self, h, a, live, op):
        n, m = live.shape[:2]
        raw = (h @ self.pairing).view(n, m, 50, 2, 2, 8)[:, :, :, :, 0]
        same = torch.stack([raw, raw.index_select(2, self.reverse)], 4)
        q = same.view(n, m, 10, 5, 2, 2, 8).permute(0, 1, 2, 4, 5, 3, 6)
        onset = (q[..., 0] - 3.7).masked_fill(~op.view(n, m, 10, 1, 1, 5), -1.0e4)
        fate = q[..., 1:] + self.last
        early, late = F.pad(onset.flatten(-2), (0, 1)).log_softmax(-1).unbind(3)
        clock = torch.cat((early[..., :10], early[..., 10:] + late), -1)
        branch = clock[..., :20, None] + fate.log_softmax(-1).flatten(3, 5)
        return torch.cat([branch.flatten(-2), clock[..., 20:]], -1)


if __name__ == "__main__":
    run(MAIN, TEST, path, Shared, build)
