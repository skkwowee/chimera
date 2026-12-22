"""Enstatite. Who dies without dealing gun damage?

Per live player after a kill, predict their opposing gun killer and
one opponent they will damage by the original kill plus 96 ticks or
round end. Both axes include nobody. When the actor damages their
own eventual killer, that opponent has priority. Otherwise label the
first opposing gun damage recipient, splitting exact ties. Include
same-tick damage. These are joint outcomes, never input selectors.
A non-gun death counts as no gun killer.

Flat normalizes all 36 paths. Stage predicts the incoming killer
then a conditional distribution over outgoing damage. Independent
removes the learned same-opponent and different-opponent corrections.
All use the same grid, seeds and draws. Development spectator study.
"""

import time
from hashlib import sha256

import numpy as np
from arfvedsonitechain16 import records
from augitescale16 import BATCH, CACHE, SEEDS, batches, inputs, pack, predict, setup, tensor, torch
from crocidolitefinish16 import F

FILE = CACHE / "enstatiteexchange-duels-local.npz"
MAIN = ("flat", "stage", "independent")
TEST = ("wrong", "mute", "borrow", "stale", "peer")
STEPS = 600


def exchange(z):
    _, shot, hit, kill, end = records(z)
    t = np.concatenate([kill[:, 5:].transpose(0, 2, 1), kill[:, :5].transpose(0, 2, 1)], 1)
    who = t < 999
    dead = who.any(2)
    assert (who.sum(2) <= 1).all()
    death = t.min(2)
    np.testing.assert_array_equal(death[dead], end[dead])
    assert not ((hit > death[..., None]) & (hit < 999)).any()
    hostile = np.concatenate([who, ~dead[..., None]], 2)
    dealt = hit.min(2)
    same = who & (hit < 999)
    first = (hit == dealt[..., None]) & (hit < 999)
    take = np.where(same.any(2, keepdims=True), same, first)
    out = np.concatenate([take / take.sum(2, keepdims=True).clip(1), (dealt == 999)[..., None]], 2)
    y = hostile[..., None] * out[:, :, None, :]
    np.testing.assert_allclose(y.sum((2, 3)), 1, atol=1e-6)
    return y.astype("f"), death, shot, hit, t


class Exchange(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 14, 0.45)
        self.eye = tensor(np.eye(5, dtype="f"))
        self.key = key

    def forward(self, x, live, _):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 7)
        z = torch.cat([v[:, :, :, :, 0], v[:, :, :, :, 1].transpose(2, 3)], 2)
        incoming = F.pad((z[..., 0] + z[..., 1] - 4.4).masked_fill(~live, -90.0), (0, 1))
        outgoing = F.pad((z[..., 2] + z[..., 3] - 4.0).masked_fill(~live, -90.0), (0, 1))
        correction = (
            z[..., 4].unsqueeze(-1) + z[..., 5].unsqueeze(3) - 0.65 + self.eye * (0.85 + z[..., 6].unsqueeze(-1))
        )
        change = F.pad(correction, (0, 1, 0, 1)) * float(self.key != "independent")
        second = outgoing.unsqueeze(3) + change
        if self.key == "stage":
            p = incoming.log_softmax(-1).unsqueeze(-1) + second.log_softmax(-1)
        else:
            p = (incoming.unsqueeze(-1) + second).flatten(3).log_softmax(-1).view(n, t, 10, 6, 6)
        return p, None


def fit(x, live, y, tr, te, seed, key):
    torch.manual_seed(seed)
    net = Exchange(len(tr), x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, _ = net(x[h], live[h], None)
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
        return predict(net, x, live, live, te)


def run():
    begin = time.monotonic()
    z, b, kit, v, mask, splits, m, save = setup()
    y = exchange(z)[0]
    np.testing.assert_allclose(y[:, :, :5].sum(3), pack(v)[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3), atol=1e-6)
    live = tensor(mask)
    target = tensor(y)
    digest = sha256()
    for key in MAIN + TEST:
        x = inputs(z, b, kit, key if key in TEST else "flat")
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, target, tr, te & m[None], seed, key) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum((2, 3)), 1, atol=2e-6)
            for p in (q.sum(2), q.sum(3)):
                assert (p[:, :, :5][~mask[m]] < 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            print(s, key, round(time.monotonic() - begin, 2), ((q - y[m]) ** 2).sum((1, 2, 3)).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - begin, 2))


if __name__ == "__main__":
    run()
