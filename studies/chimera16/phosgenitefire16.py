"""Phosgenite. Jointly assign a return kill and a second victim.

Train only on the first kill from each qualifying training reading.
In held matches use every valid rival pairing. A shared helper model
predicts 21 feasible assignments, including nobody, on four live or
masked teammate slots. Pool evidence for an interaction between both
events and for the first kill's timing. No observed kill time or
identity enters held predictions. Integrate time inside each seed and
multiply the conditional outcomes by the same held Aragonite pair law.
Primary comparison is +2 s strict 11-class trade identity Brier
against identical inputs and optimization with a single time bin.
All other contrasts exploratory. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitefire16 import FILE as FIRST
from aragonitefire16 import SEEDS, F, development, groups, tensor, torch
from phosgenitebank16 import OUT, A, C, load
from phosgenitefeatures16 import PART, build

FILE = OUT / "phosgenitefire-replies-local.npz"
STEPS = 168
BATCH = 40
MAIN = ("clock", "direct")
CONTROL = ("simple", "quiet", "wrong", "switch", "still", "back", "lag", "mute", "old", "ear", "late")


def design(f, k):
    keys = dict(action="wrong", gaze="lag", motion="back")
    if k in ("old", "ear"):
        keys["reports"] = k
    if k == "switch":
        keys["gaze"] = k

    def block(key):
        u = f[key]
        if (k == "simple" and key not in ("state", "geometry")) or (k, key) in [
            ("quiet", "action"),
            ("mute", "reports"),
            ("still", "motion"),
        ]:
            return torch.zeros_like(u)
        return f[k] if keys.get(key) == k else u

    return torch.cat([block(key) for key in PART], -1)


class Help(torch.nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.input = layer(width, 32, 1.5)
        self.shift = torch.nn.Parameter(torch.zeros(n, 1, 32, device="cuda"))
        self.out = layer(32, 12, 0.45)
        self.base = torch.nn.Parameter(torch.zeros(n, 1, 12, device="cuda"))
        self.offset = tensor(np.array([-3.2] * 3 + [-3.8] * 3 + [0.0] * 6, "f"))
        self.diagonal = tensor(np.diag([1, 1, 1, 1, 0]).astype(bool))
        self.interaction = tensor(np.outer([1.0, 1.0, 1.0, 1.0, 0], [1.0, 1.0, 1.0, 1.0, 0]).astype("f"))

    def forward(self, x, valid):
        h = F.silu(x.flatten(1, 2) @ self.input + self.shift)
        raw = F.dropout(h, 0.18, self.training) @ self.out + self.base + self.offset
        u = raw.unflatten(1, (x.shape[1], 4))
        flag = valid.unsqueeze(-1)
        pooled = (u[..., 6:] * flag).sum(-2) / flag.sum(-2).clamp_min(1)
        part = F.pad(u[..., :6].masked_fill(~flag, -60.0).transpose(-1, -2), (0, 1))
        pair = part[..., :3, :, None] + part[..., 3:, None, :]
        logits = pair + pooled[..., :3, None, None] * self.interaction
        return logits.masked_fill(self.diagonal, -80.0).flatten(-2), pooled[..., 3:]


def loss(out, y, b, k):
    score, start = out
    if k == "direct":
        return (score[..., 0, :].logsumexp(-1) - (score[..., 0, :] * y).sum(-1)).mean(1).sum()
    cost = score.logsumexp(-1) - (score * y.unsqueeze(-2)).sum(-1)
    return ((cost - 0.45 * start.log_softmax(-1)) * b).sum(-1).mean(1).sum()


def decode(out, k):
    score, start = out
    if k == "direct":
        return score[..., 0, :].softmax(-1)
    return (score.softmax(-1) * start.softmax(-1).unsqueeze(-1)).sum(-2)


def sampling(tr, te, g, k, z):
    r = g["row"]
    m = g["cut"]
    if k == "late":
        tr = tr & (z["age"] == 128)
    train = tr[:, r[:m]]
    test = te[:, r[m:]]
    assert (test.sum(0) == 1).all()
    length = test.sum(1).max()
    ix = tensor(m + np.stack([np.resize(np.flatnonzero(h), length) for h in test]))
    keep = tensor(np.arange(length)[None] < test.sum(1)[:, None])
    return train, ix, keep, tensor(np.argsort(np.where(test)[1]))


def fit(x, live, y, b, panel, k, seed):
    train, ix, keep, order = panel
    torch.manual_seed(seed)
    model = Help(len(train), x.shape[-1])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in train]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss(model(x[h], live[h]), y[h], b[h], k).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, p in zip(avg, model.parameters(), strict=True):
                    v.add_(p)
    model.eval()
    with torch.no_grad():
        for v, p in zip(avg, model.parameters(), strict=True):
            p.copy_(v / (STEPS // 2))
        result = [decode(model(x[h], live[h]), k) for h in ix.split(768, 1)]
        return torch.cat(result, 1)[keep][order]


def layout(g):
    hold = g["hold"]
    cut = g["cut"]
    u = np.searchsorted(hold, g["row"][cut:])
    e = g["edge"][cut:]
    return u, e, C[e]


def pack(q, g, law):
    u, e, c = layout(g)
    n = len(g["hold"])
    p = law[u, e, None, None] * q
    v = p.sum(2)[:, :4]
    w = p.sum(1)[:, :4]
    players = np.zeros((n, 10, 2))
    for j, value in enumerate([v, w]):
        np.add.at(players[:, :, j], (u[:, None], c), value)
    phases = np.zeros((n, 2, 4))
    event = np.stack([p[:, 4, 4], p[:, :4, 4].sum(1), p[:, 4, :4].sum(1), p[:, :4, :4].sum((1, 2))], 1)
    np.add.at(phases, (u, A[e] // 5), event)
    np.testing.assert_allclose(law.sum(1), phases.sum((1, 2)), atol=1.0e-6)
    np.testing.assert_allclose(players[:, :, 0].sum(1), phases[:, :, [1, 3]].sum((1, 2)), atol=1.0e-6)
    np.testing.assert_allclose(players[:, :, 1].sum(1), phases[:, :, 2:].sum((1, 2)), atol=1.0e-6)
    return np.c_[players.reshape(n, 20), phases.reshape(n, 8)].astype("f")


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z, g = load()
    hold = g["hold"]
    y = tensor(np.eye(25, dtype="f")[g["code"]])
    b = tensor(np.eye(3, dtype="f")[g["clock"]])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k][hold] for k in ("r", "tick")}
    with np.load(FIRST) as f:
        for k in save:
            np.testing.assert_array_equal(save[k], f[k])
        laws = {s: f[s + "_direct_edges"].astype(float).sum(2) for s in splits}
    fields, allow = build(z, g)
    f = {name: tensor(v) for name, v in fields.items()}
    del fields
    live = tensor(allow)
    valid = allow[g["cut"] :]
    u, e, _ = layout(g)
    happened = (z["src"][hold[u]] == A[e]) & (z["dst"][hold[u]] % 5 == e % 5)
    np.testing.assert_array_equal(u[happened], np.flatnonzero(z["src"][hold] >= 0))
    test = z["back"][hold, None] == np.arange(10)
    print("features ready", len(u), flush=True)
    for k in MAIN + CONTROL:
        x = design(f, k)
        for s, cv in splits.items():
            if k in CONTROL and s != "strict":
                continue
            start = time.monotonic()
            panel = sampling(*cv, g, k, z)
            pred = torch.stack([fit(x, live, y, b, panel, k, seed) for seed in SEEDS]).mean(0)
            q = pred.cpu().numpy().reshape(-1, 5, 5)
            assert np.isfinite(q).all() and q.min() >= 0
            np.testing.assert_allclose(q.sum((1, 2)), 1, atol=2.0e-6)
            assert max(q[:, :4][~valid].max(), q.transpose(0, 2, 1)[:, :4][~valid].max()) < 1.0e-6
            digest.update(q.tobytes())
            name = s + "_" + k
            v = pack(q, g, laws[s])
            save[name] = v
            save[name + "_observed"] = q[happened]
            if k == "clock":
                save[name + "_edge"] = q
            err = v[:, :20:2] - test
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                round(((err**2).sum(1) + err.sum(1) ** 2).mean(), 8),
                flush=True,
            )
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
