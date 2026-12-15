"""Share recent behavior effects across roster sizes, rotating only active teammates."""

import torch
from actorside15 import Side, run
from difference15 import Difference

MODES = ("off", "exchange", "allactive", "fullonly", "lateronly")


def rotate(x, mask, k):
    rank = mask.long().cumsum(2) - 1
    count = mask.sum(2, keepdim=True).clamp_min(1)
    step = 1 + (k - 1) % (count - 1).clamp_min(1) if k else 0
    index = (rank + step) % count
    order = torch.argsort((~mask).long(), dim=2, stable=True)
    source = order.gather(2, index)
    return x.gather(2, source[..., None].expand_as(x)) * mask[..., None]


class Active(Side):
    def readout(self, c, z, valid):
        base = Difference.readout(self, c, z, valid)
        if self.kind == "off":
            return base
        mask = valid.reshape(-1, 2, 5)
        count = mask.sum(2, keepdim=True).clamp_min(1)
        coef = (z @ self.effect).tanh().reshape(-1, 2, 5, 6)
        a = self.action
        a = (a - (a * mask[..., None]).sum(2, keepdim=True) / count[..., None]) * mask[..., None]
        enabled = torch.ones_like(base)
        if self.kind == "fullonly":
            enabled = valid.all(1)
        if self.kind == "lateronly" and self.training:
            enabled = ~valid.all(1)

        def score(k):
            term = (coef * rotate(a, mask, k)).sum(-1).sum(2) / count.squeeze(-1)
            return base + enabled * (term[:, 0] - term[:, 1])

        if not self.training:
            swapped = torch.stack([score(k).sigmoid() for k in range(1, 5)]).mean(0)
            self.records.append(torch.stack([base.sigmoid(), swapped], 1).detach().cpu().numpy())
        return score(int(self.kind == "exchange"))


def check():
    mask = torch.tensor([[[1, 0, 0, 1, 1], [0, 0, 0, 0, 0]], [[1, 1, 1, 1, 1], [0, 1, 0, 0, 0]]], dtype=torch.bool)
    x = torch.arange(20).view(2, 2, 5, 1).float()
    for k in range(5):
        actual = rotate(x, mask, k)
        torch.testing.assert_close(actual.sum(2), (x * mask[..., None]).sum(2))
        if k:
            use = mask & (mask.sum(2, keepdim=True) > 1)
            assert (actual[use] != x[use]).all()
        else:
            torch.testing.assert_close(actual, x * mask[..., None])
    print("Active rotation tests passed", flush=True)


if __name__ == "__main__":
    check()
    run("activeactor", Active, MODES)
