"""Cerussite. How does the first hit turn into a manpower gain?

Predict action onset in four bins or none. Given its bin, forecast
the first opposing gun damage pair, then whether the first gun kill
repeats that pair, reverses it or takes another path. A residual
distribution over 50 possible kills and neither covers other paths,
including ambiguous or absent hits. It pools the exact hit identity
out, so the residual can put some probability back on a repeated edge.
Integrate over all pairings before converting to net gains. Compare
direct quiet and two-second retained pair forecasts. Primary strict
first two-second retained pair Brier vs direct. Development only.
"""

import numpy as np
from cerussiteflow16 import FILE
from cerussitenet16 import design
from lazulitenet16 import OUT, F, Net, run, torch

MAIN = ("road", "air", "direct")
TEST = ("still", "silent", "rotate", "inactive", "veil", "heading", "park", "wrong", "plain")


def path(s, k):
    return OUT / f"cerussitephase-{s}-{k}-local.npz"


class Phase(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        off = (
            [-3.0, -4.5, -4.0, -3.4]
            + [-1.7] * 4
            + [0.45] * 4
            + [-0.85] * 4
            + [-4.0] * 4
            + [1.4] * 4
            + [-3.0, -3.5, -3.7, -4.8, -5.5]
            + [0.0] * 10
        )
        self.offset = torch.tensor(off, device="cuda")

    def forward(self, x, e):
        q = super().forward(x, e)
        return q[..., :4].logsumexp(2), q[..., 4:28]


def flow(b):
    with np.load(FILE) as f:
        np.testing.assert_array_equal(b["u"], f["u"])
        return dict(f)


def target(b):
    f = flow(b)
    bin = f["bucket"][:, None, None] == np.arange(4)
    y = b["y"]
    raw = np.stack([y[..., 0], y[..., 3], y[..., 5], y[..., 3] & (b["action"] >= 128)[:, None]], -1)
    terms = [bin * a[..., None] for a in (f["hit"], f["same"], f["turn"], f["rest"], y[..., 3], y[..., 0])]
    return np.concatenate([np.broadcast_to(bin, terms[0].shape), *terms, raw], -1)


def objective(q, y, _):
    clock, h = q
    action = y[:, :, 0, :4]
    flags = y[..., 4:28]
    hit, same, turn, other, keep, kill = flags.split(4, -1)
    a, s, r, o, k, d = h.split(4, -1)
    stay = 1 - action.cumsum(-1) + action
    when = (F.softplus(clock) * stay - clock * action).sum(-1)

    def choose(p, t, risk):
        return (F.pad(p, (0, 0, 0, 1)).logsumexp(2) * risk - (p * t).sum(2)).sum(-1)

    who = choose(a, hit, action)
    pair = (torch.logsumexp(torch.stack([s, r, s * 0], -1), -1) * hit - s * same - r * turn).sum((2, 3))
    rest = choose(o, other, action - (same + turn).sum(2))
    if Phase.kind == "plain":
        rest = choose(o, kill, action)
        pair = pair * 0
    finish = (F.softplus(k) * kill - k * keep).sum((2, 3))
    base = choose(d, y[..., 28:], torch.ones_like(action))
    return (0.4 * base + (0 if Phase.kind == "direct" else when + who + pair + rest + finish)).mean(1).sum()


def decode(q):
    clock, h = q
    start = clock.sigmoid()
    w = start * F.pad((1 - start[..., :3]).cumprod(-1), (1, 0), value=1.0)
    a, s, r, o, k, d = h.split(4, -1)

    def choice(t):
        return F.pad(t, (0, 0, 0, 1)).softmax(2)[..., :50, :]

    hit = choice(a)
    y = hit[..., None] * torch.stack([s, r, s * 0], -1).softmax(-1)
    same = y[..., 0]
    turn = y[..., 1].reshape(*s.shape[:2], 2, 5, 5, 4).flip(2).transpose(3, 4).reshape_as(s)
    direct = choice(d)
    merge = same + turn
    if Phase.kind == "plain":
        merge = merge * 0
    residual = (1 - merge.sum(2, keepdim=True)).clamp_min(0)
    joint = w.unsqueeze(2) * (merge + residual * choice(o))
    kept = joint * k.sigmoid()
    outcome = torch.stack(
        [joint.sum(-1), kept.sum(-1), kept[..., 2:].sum(-1), kept[..., 3], (w.unsqueeze(2) * hit).sum(-1)], -1
    )
    return torch.cat([outcome, direct, w.unsqueeze(2).expand_as(direct)], -1)


def output(b, s, k, q):
    assert q[..., :9].sum(1).max() <= 1.00001
    assert not (q[..., :9] * ~b["possible"][..., None]).any()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q[b["possible"]] * 65535).astype("u2"))


if __name__ == "__main__":
    run(Phase, target, objective, decode, MAIN, TEST, design, output, short=True)
