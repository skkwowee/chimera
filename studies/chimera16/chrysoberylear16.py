"""Chrysoberyl. Can a team predict the second participant before action?

Friendly prefix telemetry plus anonymous potential gun, step and screen
reports. Predict the next two roles for one side in two branches, early
versus a quiet second. A learned transition uses the friendly geometry
between the first and second participants, separately for the four role
combinations. Exclude a dead first victim. Compare to direct training,
dropping pair transitions, and moving reports between listeners.
Primary first quiet second-role Brier vs direct. Development only.
"""

import numpy as np
from apatiteear16 import design as earlier
from cassiteriteear16 import OUT, Ear, F, event, roles, run, torch
from cerussiteear16 import design as hearing

MAIN = ("team", "direct", "local")
TEST = ("none", "noeye", "peer", "straight", "fixed", "wrong", "gun", "step", "alone")


def path(s, k):
    return OUT / f"chrysoberylear-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = hearing(z, b, k)
    if k in ("gun", "step", "wrong"):
        alt, _ = earlier(z, b, k)
        x = torch.cat([alt[..., :-1], x[..., -5:]], -1)
    if k == "alone":
        e = e * 0
    return x, e


def target(b):
    first = roles(b["y"][..., 0])
    second = roles(event(b)["y"][..., 0])
    alarm = np.broadcast_to((b["action"] < 64)[:, None, None], first.shape)
    return np.stack([first, second, alarm], -1)


class Role(Ear):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor([-2.6, -3.1, -2.7, -3.3, -3.3, -4.2] * 2 + [-1.9], device="cuda")
        self.bridge = torch.nn.Parameter(torch.randn(n, de - 1, 4, device="cuda") * 0.06)
        self.repeat = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 2, device="cuda"))
        i = torch.arange(10, device="cuda")
        self.match = i[:, None] % 5 == i % 5
        self.block = self.match & (i[:, None] >= 5)

    def forward(self, x, e):
        n, b = x.shape[:2]
        q = super().forward(x, e).reshape(n, b, 2, 5, 13)
        a = q[..., :12].reshape(n, b, 2, 5, 2, 6).transpose(3, 4).reshape(n, b, 2, 10, 6)
        alarm = q[..., 12].logsumexp(3)
        pos = e[..., :-1].reshape(n, b * 50, -1) @ self.bridge
        change = pos.reshape(n, b, 2, 5, 5, 2, 2) * e[..., -1:, None]
        change = change.permute(0, 1, 2, 5, 3, 6, 4).reshape(n, b, 2, 10, 10)
        if self.kind == "local":
            change = change * 0
        same = self.match * self.repeat.expand(-1, b, 2, 10, 2).repeat_interleave(5, -1)
        link = a[..., None, :, 2:4] + (change + same).unsqueeze(-1)
        return alarm, a[..., :2], link.masked_fill(self.block[..., None], -1.0e4), a[..., 4:6]


def objective(out, y, _):
    alarm, p, q, d = out
    first, second, early = y.unbind(-1)
    early = early[..., 0]
    when = torch.stack([early, 1 - early], -1)
    first_loss = F.pad(p, (0, 0, 0, 1)).logsumexp(3) - (p * first[..., None]).sum(3)
    second_loss = F.pad(q, (0, 0, 0, 1)).logsumexp(4) - (q * second[..., None, :, None]).sum(4)
    joint = F.softplus(alarm) - early * alarm + ((first_loss + (second_loss * first[..., None]).sum(3)) * when).sum(-1)
    labels = torch.stack([second, second * when[..., 1:]], -1)
    direct = (F.pad(d, (0, 0, 0, 1)).logsumexp(3) - (d * labels).sum(3)).sum(-1)
    loss = 0.55 * direct + (0 if Role.kind == "direct" else joint)
    return loss.mean((1, 2)).sum()


def decode(out):
    alarm, p, q, d = out
    early = alarm.sigmoid()
    when = torch.stack([early, 1 - early], -1)
    first = F.pad(p, (0, 0, 0, 1)).softmax(3)[..., :10, :] * when.unsqueeze(3)
    second = (F.pad(q, (0, 0, 0, 1)).softmax(4)[..., :10, :] * first.unsqueeze(4)).sum(3)
    raw = F.pad(d, (0, 0, 0, 1)).softmax(3)[..., :10, :]
    return torch.cat([second.sum(-1), second[..., 1], raw[..., 0], raw[..., 1], first.sum(-1), early[..., None]], -1)


def output(b, s, k, q):
    p = q[..., :50].reshape(len(q), 2, 5, 10)
    assert p.sum(-1).max() <= 1.00001
    assert not (p.reshape(len(q), 2, 5, 2, 5) * ~b["live"].reshape(len(q), 2, 1, 1, 5)).any()
    assert (q[..., 10:20] <= q[..., :10] + 1.0e-6).all()
    np.savez_compressed(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Role, target, objective, decode, MAIN, TEST, design, output, short=True)
