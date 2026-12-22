"""Danburite. Clock race among plant, unplanted T win and CT win.

Competing hazards in five windows with a shared team representation.
Use recorded time to completion or round end only as a label. Predict
a T victory per possible plant window. Compare the resulting path
distribution with a four-way classifier sharing the tower and a separate
binary win head. Also refit a flat clock head, a direct loss and input
controls. Primary strict first four-way Brier vs the shared classifier.
Development only. Slot order T then CT as in Kornerupine.
"""

import time

import numpy as np
from danburitebank16 import FILE, OUT
from kornerupinenet16 import SEEDS, SPLIT, F, Shared, add, fit, input_data, load, prepare, tensor, torch

MAIN = ("race", "flat", "freeze")
TEST = ("empty", "silent", "rotate", "still", "shift", "peer", "veil", "inactive", "direct", "short")


def path(s, k):
    return OUT / f"danburitenet-{s}-{k}-local.npz"


class Race(Shared):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.steps = torch.nn.Parameter(torch.randn(n, 32, 21, device="cuda") * 0.075)
        self.offset = torch.nn.Parameter(torch.zeros(n, 1, 21, device="cuda"))
        self.bias2 = tensor(np.r_[np.repeat([-3.0, -2.5, -2.0, -1.0, 0.0], 3), np.zeros(6)].astype("f"))

    def forward(self, x, e):
        _, full, _ = self.hidden(x, e)
        n, b = x.shape[:2]
        f = F.dropout(full, 0.25, self.training)
        states = (f @ self.head).reshape(n, b, 2, 4) + self.bias
        steps = (f @ self.steps).reshape(n, b, 2, 21).mean(2) + self.offset + self.bias2
        return steps[..., :15].reshape(n, b, 5, 3), steps[..., 15:20], steps[..., 20], states.mean(2)


def components(q):
    x, w, a, c = q
    if Race.kind == "flat":
        logs = x.flatten(-2).log_softmax(-1).reshape_as(x)
    else:
        h = F.pad(x[..., :4, :], (0, 1)).log_softmax(-1)
        stay = F.pad(h[..., 3].cumsum(-1), (1, 0))
        logs = torch.cat([h[..., :3], x[..., 4:, :].log_softmax(-1)], -2) + stay[..., None]
    return logs, w, a, c


def objective(q, y, _):
    logs, w, a, c = components(q)
    clock = y[..., :15].reshape_as(logs)
    win = y[..., -1]
    direct = F.softplus(a) - a * win
    coarse = -(c.log_softmax(-1) * y[..., 15:19]).sum(-1)
    time = -(logs * clock).sum((2, 3))
    follow = ((F.softplus(w) - w * win[..., None]) * clock[..., 0]).sum(2)
    return (direct + coarse + (0 if Race.kind == "direct" else time + follow)).mean(1).sum()


def decode(q):
    logs, w, a, c = components(q)
    mass = logs.exp()
    success = w.sigmoid() * mass[..., 0]
    return torch.cat([mass.flatten(-2), success, a.sigmoid()[..., None], c.softmax(-1)], -1)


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
        inputs = prepare(z, k) if k in ("rotate", "still", "veil", "inactive", "alone") else base
        args = (*input_data(z, u, k, inputs), goal)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            length = "short" if k == "short" else "long"
            q = torch.stack([fit(args, z[s][..., u], length, seed, model, loss, forecast) for seed in SEEDS]).mean(0)
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
            output(bank, s, k, q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


def states(b):
    return np.eye(4)[np.where(b["event"] == 0, 1 - b["win_t"], b["event"] + 1).astype(int)]


def target(b):
    return np.c_[np.eye(15)[3 * b["phase"] + b["event"]], states(b), b["win_t"]]


def output(b, s, k, q):
    for a in (q[:, :15], q[:, 21:]):
        np.testing.assert_allclose(a.sum(1), 1.0, atol=1.0e-6)
    assert (q[:, 15:20] <= q[:, :15:3] + 1e-6).all()
    np.savez(path(s, k), u=b["u"], pred=q)


if __name__ == "__main__":
    run(Race, objective, decode, MAIN, TEST, target, output)
