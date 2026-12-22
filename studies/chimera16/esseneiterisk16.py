"""Esseneite. Can pre-kill injury predict the counter-trade?

Given a hypothetical opposing firearm kill by the original
deadline, score the fate of the finisher. Train only on actual gun
deaths. At test predict all possible ordered pairs from the pause,
including pairs with no future activity. Never use the realized
identity, shot time or wound in the input. Development only.

The eight early states describe whether this kill is within 16
ticks and whether the shooter has taken gun damage from the victim
and from another opponent after the pause through the kill tick.
The thirteen responses are survival, or a fall inside or outside
the original deadline with five possible gun respondents plus
residual. The fallen victim cannot be the respondent. Windows end
at round end or 96 ticks after the new kill. See Kosmochlor for
tied and non-gun responses. Responses are compared conditional
on death and later marginalized with frozen Focus probabilities.

All arms share one hidden layer across potential respondents, a
victim role, the early state loss and the same draws. Direct fits
independent heads. Wound links by the two injury indicators.
Chain adds kill timing. Clock uses timing alone. Control arms use
Chain with different grid inputs. Set CH16_RESULTS for scratch.
"""

import os
import time
from pathlib import Path

import numpy as np
from arfvedsonitechain16 import records
from enstatitefan16 import reverse
from kosmochlorrelay16 import CACHE, SEEDS, F, inputs, labels, setup, tensor, torch

ROOT = Path(os.environ.get("CH16_RESULTS", str(CACHE)))
FILE = ROOT / "esseneiterisk-conditional-local.npz"
MAIN = ("chain", "direct", "wound", "clock")
TEST = ("wrong", "mute", "borrow")
STEPS = 440
BATCH = 96
OPP = 5 * (np.arange(10)[:, None] < 5) + np.arange(5)
BITS = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype("f")


def outcome(z):
    _, resp, lag, end = labels(z)
    _, _, attack, _, _ = records(z)
    wound = reverse(attack)
    # Wound row is the prospective killer, columns are opponents.
    own = attack <= lag
    other = np.arange(10)[:, None, None] % 5 != np.arange(5)
    ally = (wound[:, OPP] <= lag[..., None]) & other
    death = lag < 999
    code = (lag <= 16).astype(int) + 2 * own + 4 * ally.any(3)
    later = end > 96 - z["age"][:, None, None]
    send = resp.sum(3) > 0
    who = np.where(send, 1 + resp.argmax(3) + 6 * later, 0)
    assert not (send & ~death).any()
    assert not (send & (((who - 1) % 6) == np.arange(10)[:, None] % 5)).any()
    return death, code, who, lag, end


def cases(mask, m, death):
    u, i, j = np.where(mask & (death | m[:, None, None]))
    assert mask[death].all()
    ix = death[u, i, j]
    return u, i, j, ix


def features(x, u, i, j, mask):
    slot = np.arange(5)
    a = np.where(i[:, None] < 5, slot, j[:, None])
    b = np.where(i[:, None] < 5, j[:, None], slot)
    role = i[:, None] % 5 == slot
    ok = mask[u[:, None], a, b]
    assert ok[role].all()
    return x[tensor(u[:, None]), tensor(a), tensor(b)] * tensor(ok[..., None]), tensor(role)


class Risk(torch.nn.Module):
    def __init__(self, n, d, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(d, 48, 1.35)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.head = layer(48, 16, 0.6)
        self.alt = torch.nn.Parameter(torch.zeros(n, 1, 3, 2, 1, device="cuda"))
        self.key = key
        active = np.array([key != "wound", key != "clock", key != "clock"]) * (key != "direct")
        self.bits = tensor(BITS * active)
        self.prior = tensor(np.array([-1.4, -1.5, -2.0, -3.0, -3.3, -3.2, -4.0], "f"))

    def forward(self, x, role):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.w + self.bias), 0.18, self.training)
        z = (h @ self.head).view(n, t, 5, 16)
        ok = x.abs().sum(-1) > 0
        focal = (z * role[..., None]).sum(2)
        field = z[..., 7:10].masked_fill((role | ~ok)[..., None], -90.0).logsumexp(2)
        strength = F.pad(field, (0, 1), value=-1.0).logsumexp(-1, keepdim=True)
        base = focal[..., :7] + self.prior
        base = base + F.pad(((strength - 2.0) * 0.4).expand(-1, -1, 4), (3, 0))
        p = F.pad(base, (1, 0)).log_softmax(-1)
        reply = z[..., 10:12].transpose(2, 3).masked_fill((role | ~ok).unsqueeze(2), -90.0) - 4.0
        residual = focal[..., 12:14].unsqueeze(-1) - 6.0
        raw = torch.cat([reply, residual], 3) + focal[..., 14:16, None]
        delta = (self.bits @ self.alt.flatten(3)).unsqueeze(-1)
        scores = (raw.unsqueeze(2) + delta).flatten(3)
        q = F.pad(scores, (1, 0)).log_softmax(-1)
        return p, q


def fit(x, role, y, tr, te, seed, key):
    torch.manual_seed(seed)
    net = Risk(len(tr), x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.3, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        a, b = net(x[h], role[h])
        score = (a.unsqueeze(-1) + b).flatten(2)
        loss = -score.gather(-1, y[h]).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, w in zip(avg, net.parameters(), strict=True):
                    v.add_(w)
    net.eval()
    with torch.no_grad():
        for v, w in zip(avg, net.parameters(), strict=True):
            w.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for h in ix.split(512, 1):
            a, b = net(x[h], role[h])
            p = (a.unsqueeze(-1) + b).exp()
            out.append(torch.cat([p.sum(2), p[..., 0], p[..., 1:].sum(3)], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    death, code, who, _, _ = outcome(z)
    u, i, j, ix = cases(mask, m, death)
    h = m[u]
    y = tensor((code[u, i, j] * 13 + who[u, i, j])[:, None])
    print("train pool, possible, actual", ix.sum(), h.sum(), (h & ix).sum(), flush=True)
    save.update(row=np.where(mask[m])[0], victim=i[h], foe=j[h])
    for key in MAIN + TEST:
        x, role = features(inputs(z, b, kit, key if key in TEST else "flat"), u, i, j, mask)
        for s, (train, test) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            tr = train[:, u] & ix[None]
            te = test[:, u] & h[None]
            np.testing.assert_array_equal(te.sum(0), h)
            assert not (train & test).any()
            v = torch.stack([fit(x, role, y, tr, te, seed, key) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(v[:, :13].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(v[:, 13:].sum(1), 1, atol=2e-6)
            assert v[np.arange(len(v)), 1 + i[h] % 5].max() < 1e-6
            save[s + "_" + key] = v
            loss = ((1 - v[ix[h], 0] - (who[m][death[m]] > 0).astype(float)) ** 2).mean()
            print(s, key, round(time.monotonic() - start, 2), loss, flush=True)
        del x
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    run()
