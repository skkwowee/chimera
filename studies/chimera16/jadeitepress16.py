"""Jadeite. Does an opponent's firing line persist long enough?

Reproduce Augite Split with a learned additive correction to the
first damage, gun death, finisher and reply scores. For each actor
under threat predict how many of three samples at 0, 8 and 24 ticks
offer an opening. Use the last observed velocity, frozen facing
and smoke, estimated static obstruction, flash flag and item timing.
Never use actual future positions. Current readiness allows eight
ticks. Projected readiness allows delay through that sample.

Duration uses only the cell's own line and the reverse opportunity.
Narrow adds overlapping opponents. Angle adds separation as seen
from the threatened player and the limited ability to cover two
angles. Old takes the extra block from the initial reading. Wrong
changes only projected velocity. Peer rotates the new block among
living recipients. Static holds the sight probes fixed while the
readiness window changes. All use Augite's common encoder, training
budget, seeds and draws. Development spectator forecasts only.
"""

import time
from hashlib import sha256

import numpy as np
from augitereply16 import (
    BATCH,
    CACHE,
    SEEDS,
    STEPS,
    F,
    Race,
    batches,
    check,
    collect,
    inputs,
    predict,
    setup,
    tensor,
    torch,
    truth,
)
from enstatitefan16 import geometry, local, readiness, reverse, side

FILE = CACHE / "jadeitepress-tables-local.npz"
MAIN = ("angle", "duration", "narrow")
TEST = ("old", "wrong", "peer", "static")


def sampled(z, b, kit, key="angle"):
    f = b["base"]
    a = b["wrong" if key == "wrong" else "fresh"]
    loaded, delay = readiness(z, kit, "kit")
    clear = side(f, 11, 37) == 0
    result = []
    for t, step in enumerate((0, 8, 24)):
        projected = t > 0 and key != "static"
        line = side(a, t + 1, t + 7) if projected else side(f, 29, 55)
        ray = side(a, t - 1, t + 5) if projected else side(f, 27, 53)
        ready = loaded & (delay <= max(8, step))
        gate = clear & ready[:, :, None]
        threat = gate & (line >= np.exp(-45 / 12))
        result.append(np.stack([reverse(x) for x in (threat, line * gate, gate * ray, line, ray)], 3))
    return np.stack(result, 3).astype("f")


def group(z, b, kit, key):
    v = sampled(z, b, kit, key)
    gate, power, view, aim, ray = v.transpose(4, 0, 1, 2, 3)
    dot = geometry(z)
    weights = np.sqrt((1 - dot) * 0.5) * (1 - np.eye(5, dtype="f"))
    wide = (dot <= np.cos(np.deg2rad(30))) & ~np.eye(5, dtype=bool)

    def other(x, a):
        return (x[:, :, None, :, :] * a[..., None]).max(3)

    def block(x):
        a, c, d = x.transpose(3, 0, 1, 2)
        return [a, c, d, a * c, c * d, a * c * d, (1 - a) * c, (1 - c) * d]

    u = np.concatenate([gate[:, 5:].transpose(0, 2, 1, 3), gate[:, :5].transpose(0, 2, 1, 3)], 1)
    single = [*block(gate), *block(power), *block(view), *block(gate * (1 - u)), *block(aim), *block(ray)]
    alt = other(gate, 1 - np.eye(5, dtype="f"))
    multi = [*block(gate * alt), *block(alt * power), *block(np.clip(gate.sum(2, keepdims=True) - 1, 0, 3) * gate)]
    angle = [*block(gate * other(gate, wide)), *block(gate * other(power, weights)), *block(u * other(gate, weights))]
    if key == "duration":
        multi = [np.zeros_like(single[0])] * len(multi)
    if key in ("duration", "narrow"):
        angle = [np.zeros_like(single[0])] * len(angle)
    x = np.stack(single + multi + angle, 3).astype("f")
    if key == "old":
        x = x[z["anchor"]]
    if key == "peer":
        ok = (z["state"][np.arange(len(x))[:, None], local(z), 5] > 0).reshape(-1, 5)
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        donor = (np.arange(5) + ok[:, order].argmax(2) + 1) % 5
        x = x.reshape(len(ok), 5, 5, -1)[np.arange(len(ok))[:, None], donor].reshape(x.shape)
    assert np.isfinite(x).all()
    return x


class Pressure(Race):
    def __init__(self, n, width, dim):
        super().__init__(n, width, "split")
        self.add = torch.nn.Parameter(torch.zeros(n, dim, 4, device="cuda"))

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
        reply = (z[..., 6:7] + extra[..., 3:4] - 1.7) + when
        reply = F.pad(reply, (1, 0))
        to = (z[..., 4] + extra[..., 2]).masked_fill(~live, -90.0)
        route = to[..., None, :] + self.same * (3.5 + z[..., 5])[..., None, :]
        path = scores[..., 2, None, None] + route[..., None] - 3.5 + reply.unsqueeze(3)
        p = F.pad(torch.cat([scores[..., :2].flatten(3), path.flatten(3)], 3), (0, 1)).log_softmax(-1)
        return p, None


def fit(x, live, y, tr, te, seed, u):
    torch.manual_seed(seed)
    net = Pressure(len(tr), x.shape[-1], u.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, _ = net(x[h], live[h], u[h])
        loss = -(l * y[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        return predict(net, x, live, u, te)


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    y = truth(z)
    actual = collect(y[m])
    print("later", actual[:, :, 31:].sum(), "all falls", actual[:, :, 11:20:2].sum(), flush=True)
    y = tensor(y)
    live = tensor(mask)
    digest = sha256()
    x = inputs(z, b, kit)
    for key in MAIN + TEST:
        u = tensor(group(z, b, kit, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            v = torch.stack([fit(x, live, y, tr, te & m[None], seed, u) for seed in SEEDS]).mean(0).cpu().numpy()
            q = collect(v)
            check(q, mask[m])
            assert (q[:, :, 31:] <= q[:, :, 11:20:2] + 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            cost = (q - actual) ** 2
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                cost[:, :, :21].sum((1, 2)).mean(),
                cost[:, :, 31:].sum((1, 2)).mean(),
                flush=True,
            )
        del u
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
