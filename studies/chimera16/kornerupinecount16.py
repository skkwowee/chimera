"""Kornerupine. Forecast the manpower balance at plant completion.

Each site branches into a 6 x 6 table of T and CT numbers alive at the
plant tick. Counts cannot grow after the pause. Fit main effects and
a residual table, or refit with independent numbers given site. Collapse
tables by the sign of the gap to price T wins conditional on seven paths
including no plant. Compare a direct seven-way forecast alongside on the
same encoder. Primary strict first seven-way Brier vs direct. Development.
"""

import numpy as np
from kornerupinenet16 import OUT, F, Shared, run, tensor, torch

MAIN = ("count", "separate", "freeze")
TEST = ("empty", "shift", "peer", "silent", "direct", "plain")


def path(s, k):
    return OUT / f"kornerupinecount-{s}-{k}-local.npz"


class Count(Shared):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.readout = torch.nn.Parameter(torch.randn(n, 32, 56, device="cuda") * 0.06)
        self.offset = torch.nn.Parameter(torch.zeros(n, 1, 1, 56, device="cuda"))
        sign = np.sign(np.arange(6)[:, None] - np.arange(6)[None, :])
        self.convert = tensor(np.eye(3, dtype="f")[sign.ravel() + 1])
        self.num = tensor(np.arange(6))

    def forward(self, x, e):
        h, full, live = self.hidden(x, e)
        n, b = x.shape[:2]
        f = F.dropout(full, 0.25, self.training)
        q = (f @ self.head).reshape(n, b, 2, 4) + self.bias
        site = F.pad(q[..., 0], (0, 1))
        direct = q[..., 1].mean(2)
        a = (f @ self.readout).reshape(n, b, 2, 56) + self.offset
        l, r, delta, branch, win, other = a.split([6, 6, 36, 3, 3, 2], -1)
        counts = live.reshape(n, b, 2, 2, 5).sum(-1)
        mask = self.num > counts[..., None]
        mat = l[..., None] + r[..., None, :]
        if self.kind != "separate":
            mat = mat + 0.6 * delta.reshape_as(mat)
        table = mat.masked_fill(mask[..., 0, :, None] | mask[..., 1, None, :], -1e4).flatten(-2)
        coarse = (table.softmax(-1)[..., None] * self.convert).sum(-2)
        prob = site.softmax(-1)
        joint = torch.cat([(prob[..., :2, None] * coarse).flatten(-2), prob[..., 2:]], -1)
        state = F.pad(branch.flatten(-2), (0, 1))
        price = torch.cat([win.flatten(-2), other[..., 0].mean(2, keepdim=True)], -1)
        return site, table, joint, state, price, direct


def objective(q, y, _):
    site, table, _, state, price, direct = q
    at, result, count, win = y.split([3, 7, 36, 1], -1)
    cheap = F.softplus(direct) - direct * win[..., 0]
    branch = -(result * state.log_softmax(-1)).sum(-1)
    cond = ((F.softplus(price) - price * win) * result).sum(-1)
    visit = -(at * site.log_softmax(-1)).sum(-1)
    manpower = -(at[..., :2, None] * count[:, :, None] * table.log_softmax(-1)).sum((2, 3))
    weight = 0 if Count.kind == "direct" else 0.65
    return (cheap + cond + branch + weight * (visit + manpower)).mean(1).sum()


def decode(q):
    _, _, joint, state, price, direct = q
    branch = state.softmax(-1)
    return torch.cat(
        [joint, branch, joint * price.sigmoid(), branch * price.sigmoid(), direct[..., None].sigmoid()], -1
    )


def target(b):
    count = b["roles"][..., 0].reshape(-1, 2, 5).sum(-1)
    assert (count <= b["at_read"].reshape(-1, 2, 5).sum(-1)).all()
    index = count[:, 0] * 6 + count[:, 1]
    return np.c_[np.eye(3)[b["plant_site"]], np.eye(7)[b["state"]], np.eye(36)[index], b["win_t"]]


def output(b, s, k, q):
    for i in [0, 7]:
        np.testing.assert_allclose(q[:, i : i + 7].sum(1), 1.0, atol=1.0e-6)
    assert (q[:, 14:28] <= q[:, :14] + 1e-6).all()
    np.savez(path(s, k), u=b["u"], pred=q)


if __name__ == "__main__":
    run(Count, objective, decode, MAIN, TEST, target, output)
