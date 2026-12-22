"""Sinhalite. Who restores possession after a dropped bomb?

Forecast the named pickup within 5 seconds of the pause, a still
later pickup before round end, or neither. Also predict near-term
approach to death locations and exchanges with the killer at *all*
preplant pauses, with and without C4 drops. Train the pickup terms
only on unresolved carrier deaths. Compare against disabling auxiliary
supervision and a classifier for pickup by +5s. Condition T-win and
plant probabilities on the 11 paths. Hold both branches closed
until the prediction is made. Strict development six-way Brier for
the early pickup vs no auxiliary losses is primary.
"""

import numpy as np
from sinhalitenet16 import OUT, Answer, F, run, tensor, torch
from sinhalitenet16 import target as responses

MAIN = ("joint", "single", "copy")
TEST = ("pause", "still", "blank", "body", "focus", "silent", "rotate", "inactive", "veil", "direct", "short")


def path(s, k):
    return OUT / f"sinhalitepick-{s}-{k}-local.npz"


class Pick(Answer):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.pick = torch.nn.Parameter(torch.randn(n, 24, 7, device="cuda") * 0.07)
        self.bias2 = torch.nn.Parameter(torch.zeros(n, 1, 7, device="cuda"))
        self.none = torch.nn.Parameter(torch.randn(n, 48, 4, device="cuda") * 0.05)
        self.shift = tensor(np.array([-2, -2, -2, 0, 0, 0, 0], "f"))

    def forward(self, x, e):
        a, live = self.people(x, e)
        n, b = x.shape[:2]
        f = F.dropout(a, 0.2, self.training)
        risk = (f @ self.risk + self.personal + self.start).reshape(n, b, 10, 13).masked_fill(~live, -1e4)
        loc = (f @ self.pick + self.bias2 + self.shift).reshape(n, b, 10, 7)[:, :, :5]
        team = (f.reshape(n, b, 10, 24) * live).reshape(n, b, 2, 5, 24).sum(3)
        price = team.reshape(n, b, 48) @ self.none
        logits = loc[..., :3].masked_fill(~live[:, :, :5], -1e4)
        path = F.pad(logits[..., :2].transpose(2, 3).flatten(-2), (0, 1))
        direct = F.pad(logits[..., 2], (0, 1))
        conditional = loc[..., 3:].reshape(n, b, 5, 2, 2).transpose(2, 3).reshape(n, b, 10, 2)
        return path, direct, torch.cat([conditional, price[:, :, None, :2]], 2), price[..., 2:], risk


def target(b):
    pickup = b["pickup"]
    named = b["has"][:, :5].astype(float)
    first = named * (pickup <= 320)[:, None]
    future = named - first
    path = np.c_[first, future, ~named.any(1)]
    assert (path.sum(1) == 1).all()
    return np.c_[path, b["win_t"], b["plant"], b["opened"], responses(b).reshape(len(path), -1)]


def objective(q, y, _):
    path, direct, price, plain, risk = q
    label = y[..., :11]
    truth = y[..., 11:13]
    eligible = y[..., 13]
    pick = -((path.log_softmax(-1)) * label).sum(-1)
    base = torch.cat([label[..., :5], label[..., 5:].sum(-1, keepdim=True)], -1)
    direct_loss = -(direct.log_softmax(-1) * base).sum(-1)
    values = ((F.softplus(price) - price * truth[:, :, None]) * label[..., None]).sum((2, 3))
    odds = (F.softplus(plain) - plain * truth).sum(-1)
    tasks, mask = y[..., 14:].reshape_as(torch.cat([risk, risk], -1)).split(13, -1)
    aux = (F.softplus(risk) * mask - risk * tasks).sum((2, 3))
    loss = direct_loss + (0 if Pick.kind == "direct" else pick + values)
    out = loss * eligible + 0.25 * odds + (0 if Pick.kind in ("single", "direct") else 0.025 * aux)
    return out.mean(1).sum()


def decode(q):
    path, direct, price, plain, risk = q
    p = path.softmax(-1)
    value = (p[..., None] * price.sigmoid()).sum(2)
    return torch.cat([p, direct.softmax(-1), value, plain.sigmoid()], -1)


def output(b, s, k, q):
    for i, j in ((0, 11), (11, 17)):
        np.testing.assert_allclose(q[:, i:j].sum(1), 1.0, atol=2.0e-6)
    assert not (q[:, :5] * (~b["live"][:, :5])).any()
    np.savez(path(s, k), u=b["u"], pred=q)


if __name__ == "__main__":
    run(Pick, objective, decode, MAIN, TEST, target, output)
