"""Petalite. Which teammate can answer the attacker?

Every potential victim V has up to four alternative helpers H and five
possible attackers A. Encode V-A and H-A alongside the V-H geometry.
Predict the attacker of the first hit, its timing, the named first
answer to that attacker or none, and victim survival given that answer.
The direct head pools over attacker identity before scoring V-H pairs.
Primary strict first six-way reply Brier summed over V with allies,
integrated vs direct. Development only.
"""

import numpy as np
from petalitenet16 import OUT, F, Pair, inputs, run, tensor, torch

MAIN = ("link", "range", "pool")
TEST = ("still", "pause", "silent", "rotate", "inactive", "veil", "alone", "direct")
WIDTH = 10


def path(s, k):
    return OUT / f"petalitetriad-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = inputs(z, b, k)
    u = b["u"]
    n = len(u)
    slot = z["order"][u]
    row = np.arange(n)[:, None]
    now = z["pos"][u, 2][row, slot].reshape(n, 2, 5, -1)
    old = z["pos"][u, 1][row, slot].reshape(n, 2, 5, -1)
    live = b["live"].reshape(n, 2, 5)
    mask = live[..., None] & live[:, :, None, :] & ~np.eye(5, dtype=bool)
    delta = now[:, :, :, None, :3] - now[:, :, None, :, :3]
    distance = np.linalg.norm(delta, axis=4)
    unit = delta / distance.clip(1)[..., None]
    velocity = (now[..., :3] - old[..., :3]) / 64
    toward = (velocity[:, :, None] * unit).sum(-1)
    outbound = (velocity[:, :, :, None] * unit).sum(-1)

    def face(a):
        yaw = np.deg2rad(a[..., 3])
        return (np.stack([np.cos(yaw), np.sin(yaw)], -1)[:, :, None] * unit[..., :2]).sum(-1)

    aim = face(now)
    near = np.exp(-distance / 550)
    info = (
        np.stack(
            [
                near,
                distance.clip(max=3200) / 1600,
                near**2,
                abs(delta[..., 2]).clip(max=250) / 100,
                aim,
                aim - face(old),
                toward,
                outbound,
                toward - outbound,
            ],
            -1,
        )
        * mask[..., None]
    )
    if k == "range":
        info *= 0
    if k == "pause":
        info[..., 5:] = 0
    attr = np.concatenate([info, mask[..., None]], -1).reshape(n, 2, 5, -1)
    return torch.cat([x, tensor(attr.astype("f"))], -1), e


class Link(Pair):
    def __init__(self, n, da, de):
        super().__init__(n, da - 5 * WIDTH, de)

        def weight(i, j, size=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (size / i**0.5))

        self.pair = weight(32, 28)
        self.near = weight(WIDTH - 1, 12, 0.6)
        self.read = weight(12, 5, 0.5)
        self.start = tensor(np.array([-2.0, 0.0, -1.0, -2.0, -3.0], "f"))
        self.b = torch.nn.Parameter(torch.zeros(n, 1, 5, device="cuda"))
        self.a = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 1, 4, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        local = x[..., -5 * WIDTH :].reshape(n, b, 2, 5, 5, WIDTH)
        relation = (local[..., :-1].reshape(n, b * 50, -1) @ self.near).reshape(n, b, 2, 5, 1, 5, 12)
        h = self.embed(x[..., : -5 * WIDTH], e)
        parts = F.dropout(h.reshape(n, b * 50, 32), 0.15, self.training) @ self.pair
        v, ally, state = parts.reshape(n, b, 2, 5, 5, 28).split([12, 12, 4], -1)
        active = e[..., -1] > 0
        state = (state + self.a).masked_fill(~active[..., None], -1e4)
        helper = ally.transpose(3, 4)
        if self.kind == "pool":
            helper = helper.mean(3, keepdim=True)
        combined = F.silu(v[..., None, :] + helper[:, :, :, None] + relation)
        logits = F.dropout(combined.reshape(n, b * 250, 12), 0.12, self.training) @ self.read + self.start + self.b
        logits = logits.reshape(n, b, 2, 5, 5, 5, 5)
        allowed = local[..., -1] > 0
        logits = logits.masked_fill(~allowed.unsqueeze(4).unsqueeze(-1), -1e4)
        direct = (logits[..., 3:] * active[..., None, None]).sum(4) / active.sum(4, keepdim=True).clamp_min(1)[
            ..., None
        ]
        return state, logits[..., :3], direct.masked_fill(~allowed[..., None], -1e4)


def target(b):
    n = len(b["u"])
    attacker = b["shooter"]
    link = (attacker[..., None] < 10) & (attacker[..., None] % 5 == np.arange(5))
    y = b["y"]
    flags = link[..., None] & y[..., [0, 3, 6, 7]][:, :, None]
    help = b["helper"] * 1.0
    help /= help.sum(2, keepdims=True).clip(1)
    weight = link[..., None] * help[:, :, None]
    quick = weight * (b["delay"] <= 32)[..., None, None]
    survival = weight * y[..., 5, None, None]
    return np.concatenate([flags, weight, quick, survival], -1).reshape(n, 2, 5, 5, 19)


def choice(q):
    return F.pad(q, (0, 1)).log_softmax(-1)[..., :-1]


def event(q, y):
    total = F.pad(q, (0, 1)).logsumexp(-1)
    return total - (q * y).sum(-1)


def objective(q, y, _):
    state, ans, direct = q
    hit, late, down, trade = y[..., :4].unbind(-1)
    response, quick, live = y[..., 4:].split(5, -1)
    s, when, fall, back = state.unbind(-1)
    p, fast, alive = ans.unbind(-1)

    def binary(z, a, risk):
        return F.softplus(z) * risk - z * a

    pair = event(s, hit) + (binary(when, late, hit) + binary(fall, down, hit) + binary(back, trade, down)).sum(4)
    names = (F.pad(p, (0, 1)).logsumexp(-1) * hit - (p * response).sum(-1)).sum(-1)
    follow = (binary(fast, quick, response) + binary(alive, live, response)).sum((4, 5))
    raw = event(direct[..., 0], response.sum(4)) + event(direct[..., 1], live.sum(4))
    return (pair + raw + (0 if Link.kind == "direct" else names + follow)).mean((1, 2, 3)).sum()


def decode(q):
    state, ans, direct = q
    hit = choice(state[..., 0]).exp()
    help = hit[..., None] * choice(ans[..., 0]).exp()
    fast = help * ans[..., 1].sigmoid()
    alive = help * ans[..., 2].sigmoid()
    late = hit * state[..., 1].sigmoid()
    unsupported = (hit - help.sum(-1)).clamp_min(0)
    later = unsupported * state[..., 1].sigmoid()
    result = torch.cat(
        [
            help.sum(4),
            choice(direct[..., 0]).exp(),
            alive.sum(4),
            choice(direct[..., 1]).exp(),
            fast.sum(4),
            hit,
            help.sum(5),
            later,
            late,
        ],
        -1,
    )
    return result.flatten(2, 3)


def output(b, s, k, q):
    assert q.reshape(len(q), 10, 9, 5).sum(3).max() <= 1.00001
    near = q[:, :, :5].reshape(len(q), 2, 5, 5)
    assert not np.diagonal(near, axis1=2, axis2=3).any()
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Link, target, objective, decode, MAIN, TEST, design, output, short=True)
