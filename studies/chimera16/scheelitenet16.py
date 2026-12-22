"""Scheelite. Forecast a ten-way race with an explicit no-damage state.

Each V and its nearest A has two sets of incoming edges. Both sets of
five compete on one clock in four bins. First scorer is labeled relative
to V, opponents then allies. If a helper scores we predict V staying safe
and A falling, otherwise we predict fatal opening damage to V and a gun
trade after it. Compare to direct scorers sharing the encoder.
Primary summed 11-way Brier over V with teammates at first strict
development reads. All ten slots, spectator telemetry only.
"""

import numpy as np
from petalitenet16 import SEEDS, SPLIT, F, add, fit, inputs, load, tensor, time, torch
from scheelitebank16 import FILE, OUT

MAIN = ("clock", "still", "alone")
TEST = ("flat", "silent", "rotate", "inactive", "veil", "direct", "short", "local", "basic")


def path(s, k):
    return OUT / f"scheelitenet-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = inputs(z, b, k)
    n = len(x)
    v = x.reshape(n, 10, -1)
    edge = e.reshape(n, 10, 5, -1)
    a = tensor(b["rival"])
    row = torch.arange(n, device="cuda")[:, None]
    match = edge[row, a]
    key = (a % 5)[..., None, None] == torch.arange(5, device="cuda")[None, None, :, None]
    me = torch.eye(5, device="cuda").repeat(2, 1).reshape(1, 10, 5, 1).expand(n, -1, -1, -1)
    active = edge[..., -1:].amax(2, keepdim=True)
    mode = torch.ones_like(me)
    against = torch.cat([edge[..., :-1], -mode, key.float(), edge[..., -1:]], 3)
    support = torch.cat([match[..., :-1], mode, me, match[..., -1:] * active], 3)
    incoming = torch.cat([against, support], 2)
    actor = torch.cat([v, v[row, a]], 2)
    if k == "local":
        actor = actor * 0
    return actor, incoming


class Net(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, size=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (size / i**0.5))

        self.actor = weight(da, 32)
        self.duel = weight(de - 1, 32)
        self.read = weight(32, 12, 0.45)
        self.offset = tensor(np.array([-4.8, -4.6, -3.8, -3.6, 2.0, 0.3, -1.0, -2.5, -3.2, -3.7, -4.0, -4.4], "f"))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 12, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        actor = (x.reshape(n, b * 10, -1) @ self.actor).reshape(n, b * 10, 1, 32)
        duel = (e[..., :-1].reshape(n, b * 100, -1) @ self.duel).reshape(n, b * 10, 10, 32)
        h = F.silu(actor + duel).reshape(n, b * 100, 32)
        raw = F.dropout(h, 0.14, self.training) @ self.read + self.offset + self.bias
        return raw.reshape(n, b, 10, 10, 12).masked_fill(e[..., -1:] <= 0, -1e4)


def target(b):
    src = b["src"]
    self_team = src // 5 == (np.arange(10) // 5)
    pick = ((src % 5 + 5 * self_team)[..., None] == np.arange(10)) & (src[..., None] < 10)
    time = np.searchsorted([31, 63, 160, 320], b["lag"])[..., None] == np.arange(4)
    return np.concatenate([pick[..., None] & time[:, :, None], pick[..., None] & b["y"][:, :, None, :]], 3)


def objective(q, y, _):
    t = q[..., :4]
    event = y[..., :4]
    if Net.kind == "flat":
        clock = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        a = event.sum(3)
        clock = (F.pad(t, (0, 0, 0, 1)).logsumexp(3) * (1 - a.cumsum(-1) + a)).sum(-1)
    clock = clock - (t * event).sum((3, 4))
    loss, own, assist, safe, late, convert, down, trade, untraded, _ = y[..., 4:].unbind(-1)
    eligibility = torch.stack([assist, safe, loss, down], -1)
    flags = torch.stack([safe, convert, down, trade], -1)
    bins = q[..., 4:8]
    outcome = (F.softplus(bins) * eligibility - bins * flags).sum((3, 4))
    direct = q[..., 8:]
    labels = torch.stack([loss + own + assist, safe, late, untraded], -1)
    raw = F.pad(direct, (0, 0, 0, 1)).logsumexp(3) - (direct * labels).sum(3)
    return (
        (raw[..., 0] + 0.4 * raw[..., 1:].sum(-1) + (0 if Net.kind == "direct" else clock + outcome)).mean((1, 2)).sum()
    )


def decode(q):
    t = q[..., :4]
    if Net.kind == "flat":
        event = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :40].reshape_as(t)
    else:
        p = F.pad(t, (0, 0, 0, 1)).softmax(3)
        event = p[..., :10, :] * F.pad(p[..., 10:, :3].cumprod(-1), (1, 0), value=1.0)
    prob = event.sum(-1)
    delayed = event[..., 2:].sum(-1)
    raw = F.pad(q[..., 8:], (0, 0, 0, 1)).softmax(3)[..., :10, :]
    ally = 1.0 - torch.eye(5, device=q.device).repeat(2, 1)
    safe, fall, fatal, trade = q[..., 4:8].sigmoid().unbind(-1)
    cover = safe[..., 5:] * ally
    held = prob[..., 5:] * cover
    late = delayed[..., 5:] * cover
    down = prob[..., :5] * fatal[..., :5]
    back = down * trade[..., :5]

    def group(a):
        return [a[..., :5].sum(-1), (a[..., 5:] * (1 - ally)).sum(-1), (a[..., 5:] * ally).sum(-1)]

    tasks = torch.stack(
        [
            *group(prob),
            held.sum(-1),
            late.sum(-1),
            (held * fall[..., 5:]).sum(-1),
            down.sum(-1),
            back.sum(-1),
            (down - back).sum(-1),
            delayed[..., :5].sum(-1),
        ],
        -1,
    )
    base = torch.stack([*group(raw[..., 0]), raw[..., 1].sum(-1), raw[..., 2].sum(-1), raw[..., 3].sum(-1)], -1)
    return torch.cat([tasks, base, prob, raw[..., 0], held, late], -1)


def output(b, s, k, q):
    assert q[..., 16:26].sum(-1).max() <= 1.00001
    assert not (q * (~b["live"])[..., None]).any()
    np.testing.assert_allclose(q[..., :3].sum(-1), q[..., 16:26].sum(-1), atol=1.0e-6)
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


def run(model, goal, loss, forecast, main, test, design, save, short=False):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    with np.load(FILE) as f:
        b = dict(f)
    u = b["u"]
    y = tensor(goal(b).astype("f"))
    for k in main + test:
        model.kind = k
        args = (*design(z, b, k), y)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            length = "short" if short or k == "short" else "long"
            q = torch.stack([fit(args, z[s][..., u], length, seed, model, loss, forecast) for seed in SEEDS]).mean(0)
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
            save(b, s, k, q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Net, target, objective, decode, MAIN, TEST, design, output)
