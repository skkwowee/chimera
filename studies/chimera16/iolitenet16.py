"""Iolite. Forecast 3 seconds of losses with full return windows.

For each victim use competing risks over five shooters in three windows.
A death is followed by the killer surviving or falling and, if falling,
being traded. For late untraded deaths also predict whether it was the
first death. Integrate products within seed. Compare against direct
multinomial heads, joint time/identity softmax, training duration and
movement, other-player pressure, smoke and sound controls. Primary is
strict full-budget delayed untraded Brier against the direct prediction.
Development only. Spectator telemetry. Save only live edges in fixed-point
with resolution 1/65535. All score functions use the same precision.
"""

import time

import numpy as np
from benitoiteall16 import OUT, RAYS, SEEDS, SPLIT, F, fit, prepare, pulses, tensor, torch
from iolitebank16 import RESULT, saved

MAIN = ("hazard", "joint", "short")
TEST = ("still", "alone", "silent", "rotate", "veil", "inactive", "direct", "sequence")
DIRECT = (0, 2, 5, 6)


def data():
    z = saved()
    with np.load(RESULT) as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(f[key], z[key])
        z.update(dict(f))
    return z


def load():
    z = data()
    z["reports"] = pulses(z)
    with np.load(RAYS) as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(f[key], z[key])
        z["matrix"] = f["rays"]
    return z


def path(s, k):
    return OUT / f"iolitenet-{s}-{k}-local.npz"


def valid(z):
    live = z["pos"][:, 2, :, 5].reshape(-1, 2, 5) > 0
    return live[..., None] & live[:, ::-1, None, :]


def store(z, file, q):
    ok = valid(z)
    assert q.shape == (*ok.shape, 11)
    assert np.isfinite(q).all() and q.min() >= 0 and q.sum(3).max() < 1.00001
    assert not q[~ok].any()
    assert (q[..., 6] <= q[..., 5] + 1e-6).all() and (q[..., 5] <= q[..., 4] + 1e-6).all()
    np.testing.assert_allclose(q[..., 2] + q[..., 3], q[..., 0], atol=2e-7)
    np.savez(file, r=z["r"], tick=z["tick"], pred=np.rint(q[ok] * 65535).astype("u2"))


def read(z, s, k, fn=path):
    ok = valid(z)
    a = np.zeros((*ok.shape, 11))
    with np.load(fn(s, k)) as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(f[key], z[key])
        a[ok] = f["pred"] / 65535
    return a


def target(z):
    bins = (z["branch"][..., None] == np.arange(3))[..., None, :]
    y = z["truth"]
    phase = np.concatenate([bins * y[..., j : j + 1] for j in (0, 1, 2)], -1)
    return tensor(np.concatenate([phase, y[..., DIRECT]], -1).astype("f"))


class Duel(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.edge = weight(de - 1, 32)
        self.me = weight(da, 32)
        self.head = weight(32, 14, 0.45)
        self.shift = tensor(
            np.array([-5.8, -5.7, -4.4, 1.7, 1.7, 1.7, 2.0, 2.0, 2.0, 0.0, -4.0, -6.0, -4.5, -5.0], "f")
        )
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 14, device="cuda"))

    def representation(self, x, e):
        n, b = x.shape[:2]
        p = e[..., :-1].reshape(n, b * 50, -1) @ self.edge
        a = (x.reshape(n, b * 10, -1) @ self.me).reshape(n, b * 10, 1, 32)
        return F.silu(p.reshape(n, b * 10, 5, 32) + a)

    def forward(self, x, e):
        n, b = x.shape[:2]
        h = self.representation(x, e)
        v = F.dropout(h.flatten(1, 2), 0.13, self.training) @ self.head + self.shift + self.bias
        return v.reshape(n, b, 2, 5, 5, 14).masked_fill(e[..., -1:] <= 0, -1e4)


def loss(p, y, k, joint=False):
    events, secure, trade = y[..., :9].split(3, -1)
    fail = events - secure
    score = p[..., :3]
    if joint:
        wait = F.pad(score.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        a = events.sum(4)
        risk = 1 - a.cumsum(-1) + a
        wait = (F.pad(score, (0, 0, 0, 1)).logsumexp(4) * risk).sum(-1)
    death = wait - (score * events).sum((4, 5))
    eligible = torch.cat([events, fail, (events - trade)[..., 2:3]], -1)
    labels = torch.cat([secure, trade, y[..., -1:]], -1)
    branch = (F.softplus(p[..., 3:10]) * eligible - labels * p[..., 3:10]).sum((4, 5))
    raw = p[..., 10:]
    direct = (F.pad(raw, (0, 0, 0, 1)).logsumexp(4) - (raw * y[..., 9:]).sum(4)).sum(-1)
    both = (0 if k == "direct" else death + branch) + (0 if k == "sequence" else 0.4 * direct)
    return both.mean((1, 2, 3)).sum()


def forecast(p, joint=False):
    raw = p[..., :3]
    if joint:
        event = F.pad(raw.flatten(-2), (0, 1)).softmax(-1)[..., :15].reshape_as(raw)
    else:
        probs = F.pad(raw, (0, 0, 0, 1)).softmax(4)
        wait = F.pad(probs[..., 5:, :2].cumprod(-1), (1, 0), value=1.0)
        event = probs[..., :5, :] * wait
    live = event * p[..., 3:6].sigmoid()
    trade = (event - live) * p[..., 6:9].sigmoid()
    safe = event - trade
    late = safe[..., 2]
    chain = torch.stack(
        [event.sum(-1), live.sum(-1), trade.sum(-1), safe.sum(-1), event[..., 2], late, late * p[..., 9].sigmoid()], -1
    )
    direct = F.pad(p[..., 10:], (0, 0, 0, 1)).softmax(4)[..., :5, :]
    return torch.cat([chain, direct], -1)


def train(args, z, s, k, model=Duel):
    start = time.monotonic()

    def score(p, y, unused):
        return loss(p, y, k, k == "joint")

    def predict(p):
        return forecast(p, k == "joint")

    repeat = "short" if k == "short" else "long"
    q = torch.stack([fit(args, z[s], repeat, seed, model, score, predict) for seed in SEEDS]).mean(0).cpu().numpy()
    print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)
    return q


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    y = target(z)
    base = prepare(z, "squad")
    for k in MAIN + TEST:
        args = (*(base if k in MAIN + ("direct", "sequence") else prepare(z, k)), y)
        for s in SPLIT if k in MAIN else ("strict",):
            store(z, path(s, k), train(args, z, s, k))


if __name__ == "__main__":
    main()
