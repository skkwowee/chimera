"""Kornerupine. Which of ten players will contest a future plant?

Integrate over Sugilite's three possible plant outcomes within seed.
Conditional tree for each actor on each site. Survive to plant, be
near it and have support, face resistance. Also predict gun contact,
clean damage and traded deaths. All are zero for a round without a
plant. Compare independent logits on the same encoder. Primary is
strict first team support summed over ten actors. Development only.
"""

import time

import numpy as np
from kornerupinebank16 import FILE
from sugiliteplant16 import OUT, SEEDS, SPLIT, F, Plan, add, fit, input_data, load, logits, prepare, tensor, torch

MAIN = ("role", "freeze", "empty")
TEST = ("silent", "shift", "peer", "plain", "solo", "direct", "reverse")


def path(s, k):
    return OUT / f"kornerupinenet-{s}-{k}-local.npz"


class Shared(Plan):
    def hidden(self, x, e):
        n, b = x.shape[:2]
        live = x[..., -1:] > 0
        h = (e.flatten(1, 2) @ self.duel).reshape(n, b, 1, 10, 24)
        v = (x.reshape(n, b * 20, -1) @ self.move).reshape(n, b, 2, 10, 24)
        h = F.silu(h + v) * live
        p = h.reshape(n, b, 2, 2, 5, 24).sum(4).reshape(n, b * 2, 48)
        u = F.silu(p @ self.site)
        peer = (u @ self.match).reshape(n, b, 2, 32).flip(2)
        full = u if self.kind == "solo" else u + peer.flatten(1, 2)
        return h, full, live


class Role(Shared):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.person = torch.nn.Parameter(torch.randn(n, 24, 14, device="cuda") * 0.09)
        self.context = torch.nn.Parameter(torch.randn(n, 32, 14, device="cuda") * 0.05)
        self.offset = tensor(np.array([0.4, 0, -0.6, -1, -3, 0, -1, -1, -1.5, -2, -3, -5, -2, -3], "f"))

    def forward(self, x, e):
        h, full, live = self.hidden(x, e)
        n, b = x.shape[:2]
        f = F.dropout(full, 0.25, self.training)
        q = (f @ self.head).reshape(n, b, 2, 4) + self.bias
        act = (h.reshape(n, b * 20, 24) @ self.person).reshape(n, b, 2, 10, 14)
        p = act + (f @ self.context).reshape(n, b, 2, 1, 14) + self.offset
        return q, p.masked_fill(~live, -1e4)


def objective(out, y, _):
    q, r = out
    p, w, a = logits(q)
    site = y[..., :3]
    win = y[..., 3]
    direct = F.softplus(a) - a * win
    plan = -(site * p.log_softmax(-1)).sum(-1)
    follow = ((F.softplus(w) - w * win[..., None]) * site).sum(-1)
    truth = y[..., 4:].reshape(*y.shape[:2], 10, 7)
    live, near, fight, _, _, support, _ = truth.unbind(-1)
    risk = torch.stack([torch.ones_like(live), live, live, fight, live, near, support], -1)
    raw = r[..., 7:].mean(2)
    simple = (F.softplus(raw) - raw * truth).sum((2, 3))
    cond = r[..., :7]
    term = (F.softplus(cond) * risk[:, :, None] - cond * truth[:, :, None]).sum((3, 4))
    chain = (term * site[..., :2]).sum(2)
    loss = direct + plan + follow + 0.2 * simple
    if Role.kind != "direct":
        loss = loss + 0.3 * chain
    return loss.mean(1).sum()


def decode(out):
    q, r = out
    p, w, a = logits(q)
    prob = p.softmax(-1)
    live, near, fight, clean, trade, support, contest = r[..., :7].sigmoid().unbind(-1)
    tasks = torch.stack(
        [
            live,
            live * near,
            live * fight,
            live * fight * clean,
            live * trade,
            live * near * support,
            live * near * support * contest,
        ],
        -1,
    )
    chain = (prob[..., :2, None, None] * tasks).sum(2)
    raw = r[..., 7:].mean(2).sigmoid()
    return torch.cat([prob, prob * w.sigmoid(), a.sigmoid()[..., None], chain.flatten(-2), raw.flatten(-2)], -1)


def run(model, loss, forecast, main, test, target, output):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    with np.load(FILE) as f:
        bank = dict(f)
    u = bank["u"]
    goal = tensor(target(bank).astype("f"))
    base = prepare(z, "squad")
    for k in main + test:
        model.kind = k
        args = (*input_data(z, u, k, base), goal)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            q = torch.stack([fit(args, z[s][..., u], "long", seed, model, loss, forecast) for seed in SEEDS]).mean(0)
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
            output(bank, s, k, q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


def target(b):
    return np.c_[np.eye(3)[b["plant_site"]], b["win_t"], b["roles"].reshape(len(b["u"]), -1)]


def output(b, s, k, q):
    np.testing.assert_allclose(q[:, :3].sum(1), 1.0, atol=1.0e-6)
    assert (q[:, 3:6] <= q[:, :3] + 1e-6).all()
    actor = q[:, 7:].reshape(len(q), 2, 10, 7)
    assert not (actor * (~b["at_read"])[:, None, :, None]).any()
    assert (actor[:, 0, :, 1:] <= actor[:, 0, :, :1] + 1e-6).all()
    np.savez(path(s, k), u=b["u"], pred=q)


if __name__ == "__main__":
    run(Role, objective, decode, MAIN, TEST, target, output)
