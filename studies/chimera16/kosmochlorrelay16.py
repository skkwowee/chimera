"""Kosmochlor. Which teammate will avenge the next gun death?

Keep the Omphacite Focus inputs and Augite paths per potential
victim. When the actual gun killer dies in the 96 ticks beginning
at the kill, also predict who gun-kills them. Any other death
or a same-tick reply is residual. Normalize over the victim's
other living teammates and residual. Death of the finisher can be
inside or after the initial exchange deadline. All windows truncate
at round end. The same death may answer more than one frag.

Direct learns a separate identity logit. Shared reuses the
reverse-direction first-damage score with a learned correction.
Cover also gives the reply branch the log of summed support.
Change only the shared encoder inputs for movement, activity and
cue controls. The additional Focus inputs are the same throughout.
All forecasts integrate predicted finishers and their opponents
per seed. Development only. Keep individual probabilities local.
"""

import time
from hashlib import sha256

import numpy as np
from arfvedsonitechain16 import OUT, window
from augitereply16 import (
    BATCH,
    CACHE,
    SEEDS,
    F,
    Race,
    batches,
    check,
    collect,
    inputs,
    setup,
    targets,
    tensor,
    torch,
    truth,
)
from omphacitemodel16 import group, local

FILE = CACHE / "kosmochlorrelay-replies-local.npz"
MAIN = ("cover", "shared", "direct")
TEST = ("wrong", "mute", "borrow")
STEPS = 640


def labels(z):
    y = truth(z)
    _, lag, reply = targets(z)
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 192)
    _, t, i, j, g, k, _ = e.T
    gun = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (g == 1) & (k == 1)
    who = np.full((len(y), 10), 5)
    who[a[gun], j[gun]] = i[gun] % 5
    slots = local(z)
    opp = np.arange(5) + 5 * (np.arange(10)[:, None] < 5)
    by = who[np.arange(len(y))[:, None], slots][:, opp]
    by = np.where(reply > lag, by, 5)
    lost = collect(y)[:, :, 11:20:2]
    answer = lost[..., None] * np.eye(6, dtype="f")[by]
    row, u, v, w = np.where(answer[..., :5] > 0)
    assert (u % 5 != w).all()
    live = z["state"][np.arange(len(y))[:, None], slots, 5] > 0
    assert live[row, 5 * (u // 5) + w].all()
    assert (reply[row, u, v] > lag[row, u, v]).all()
    return y, answer, lag, reply


class Relay(Race):
    def __init__(self, n, width, dim, key):
        super().__init__(n, width, key)
        self.add = torch.nn.Parameter(torch.zeros(n, dim, 4, device="cuda"))
        self.other = tensor((np.arange(10)[:, None] % 5 != np.arange(5))[:, None, :])
        self.opp = tensor(np.arange(5) + 5 * (np.arange(10)[:, None] < 5))

    def forward(self, x, live, mask):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 12)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        extra = (mask.flatten(1, 3) @ self.add).view(n, t, 10, 5, 4)
        raw = (z[..., 0] + extra[..., 0] - 3.8).masked_fill(~live, -90.0)
        scores = raw[..., None] + z[..., 1:4] + self.base
        scores = scores + F.pad(extra[..., 1:2], (2, 0))
        when = F.pad(z[..., 7:8], (1, 0)).log_softmax(-1)
        support = z[..., 8] + 1.5
        if self.key != "direct":
            support = support + 0.65 * (raw + 3.8)
        support = support.masked_fill(~live, -90.0)[:, :, self.opp, :]
        pool = F.pad(support.masked_fill(~self.other, -90.0), (0, 1))
        mass = pool.logsumexp(-1, keepdim=True)
        named = pool - mass
        reply = (z[..., 6:7] + extra[..., 3:4] - 1.7) + when
        if self.key not in ("direct", "shared"):
            reply = reply + 0.5 * (mass - 2.5)
        reply = F.pad(reply, (1, 0))
        to = (z[..., 4] + extra[..., 2]).masked_fill(~live, -90.0)
        route = to[..., None, :] + self.same * (3.5 + z[..., 5])[..., None, :]
        path = scores[..., 2, None, None] + route[..., None] - 3.5 + reply.unsqueeze(3)
        p = F.pad(torch.cat([scores[..., :2].flatten(3), path.flatten(3)], 3), (0, 1)).log_softmax(-1)
        return p, named


def fit(x, live, y, tr, te, seed, u, target, key):
    torch.manual_seed(seed)
    net = Relay(len(tr), x.shape[-1], u.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, p = net(x[h], live[h], u[h])
        loss = -(l * y[h]).sum() - (p * target[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    net.eval()
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for h in ix.split(32, 1):
            p, r = net(x[h], live[h], u[h])
            path = p.exp()
            fall = path[..., 10:85].unflatten(-1, (5, 5, 3)).sum(3)[..., 1:].sum(-1)
            out.append(torch.cat([path, (fall[..., None] * r.exp()).flatten(3)], 3))
        return torch.cat(out, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    y, target, _, _ = labels(z)
    print("any", target[m].sum(), "named", target[m, :, :, :5].sum(), flush=True)
    actual = collect(y[m])
    y = tensor(y)
    answer = tensor(target)
    live = tensor(mask)
    digest = sha256()
    u = tensor(group(z, b, kit, "focus"))
    for key in MAIN + TEST:
        x = inputs(z, b, kit, key if key in TEST else "flat")
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            v = (
                torch.stack([fit(x, live, y, tr, te & m[None], seed, u, answer, key) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            q = collect(v[:, :, :86])
            r = v[:, :, 86:].reshape(-1, 10, 5, 6)
            check(q, mask[m])
            np.testing.assert_allclose(r.sum(3), q[:, :, 11:20:2], atol=1e-6)
            assert (r[:, :, :, :5] * np.eye(5)[np.arange(10) % 5, None, :]).max() < 1e-6
            save[s + "_" + key] = np.concatenate([q, v[:, :, 86:]], 2)
            digest.update(v.tobytes())
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                ((q - actual)[:, :, :21] ** 2).sum((1, 2)).mean(),
                ((target[m] - r) ** 2).sum() / m.sum(),
                flush=True,
            )
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
