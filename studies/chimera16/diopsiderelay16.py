"""Diopside. Does teammate damage arrive while a player is alive?

Each active player i gets the opponent j selected by Aegirine.
Time the first opposing gun damage on j by any teammate of i,
excluding i even if i hit j first. Split ties between helpers.
Stop at the original kill plus 96 ticks or round end. Death of i
uses any cause. Award one of three outcomes per helper, i alive
at deadline, help strictly before death, or help at or after death.
Add death without help and survival without help. No intention
or causal rescue labels. Offline development forecasts only.

Estimate two clocks for each player over ticks 1-4, 5-8, 9-16,
17-32 and later. Integrate both to parameterize the probability
that damage comes first. For equal bins start near a uniform
within-bin ordering. Learn a logit adjustment for the ordered
events and a joint mass offset. Direct learns order without clock
supervision. Independent drops both offsets. All model the same
17 paths. Test movement, cue, history and equipment controls.
"""

import time
from hashlib import sha256

import numpy as np
from aegirineorder16 import choose
from arfvedsonitechain16 import records
from augitescale16 import BATCH, CACHE, SEEDS, batches, inputs, predict, setup, tensor, torch
from crocidolitefinish16 import F

FILE = CACHE / "diopsiderelay-events-local.npz"
MAIN = ("clock", "direct", "independent")
TEST = ("wrong", "mute", "borrow", "peer", "old")
STEPS = 520
SELF = np.eye(5, dtype="f")[np.arange(10) % 5]


def events(z, j, match):
    _, _, hit, kill, end = records(z)

    def times(t):
        v = np.concatenate([t[:, 5:].transpose(0, 2, 1), t[:, :5].transpose(0, 2, 1)], 1)
        return v[np.arange(len(j))[:, None], j]

    h = np.where((SELF[None] > 0) | (match.sum(2, keepdims=True) == 0), 999, times(hit))
    when = h.min(2)
    first = (h == when[..., None]) & (h < 999)
    who = first / first.sum(2, keepdims=True).clip(1)
    death = np.where(end <= 96 - z["age"][:, None], end, 999)
    fall = death < 999
    status = np.stack([~fall, fall & (when < death), fall & (when >= death)], 2)
    paths = who[..., None] * status[:, :, None]
    y = np.concatenate(
        [paths.reshape(len(j), 10, 15), ((when == 999) & fall)[..., None], ((when == 999) & ~fall)[..., None]], 2
    )
    ok = match.sum(2) > 0
    y *= ok[..., None]
    np.testing.assert_allclose(y.sum(2), ok, atol=1e-6)

    def bins(t):
        return np.eye(5, dtype="f")[np.searchsorted([4, 8, 16, 32], t)] * (t < 999)[..., None]

    clock = np.concatenate([bins(death), (who[..., None] * bins(when)[:, :, None]).reshape(len(j), 10, 25)], 2)
    assert not (clock[~ok] > 0).any()
    return y.astype("f"), clock.astype("f"), when, death, h, times(kill)


class Relay(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 28, 0.45)
        self.eye = tensor(SELF)
        self.order = tensor(
            np.triu(np.ones((5, 5), "f"), 1) + np.diag(np.array([0.375, 0.375, 0.4375, 0.46875, 0.4875], "f"))
        )
        self.key = key

    def forward(self, x, live, match):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 14)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        # z is indexed by recipient then possible attacker.
        j = (match @ z.flatten(3)).view(n, t, 10, 5, 14)
        valid = (match @ live.float() > 0) & (self.eye == 0)
        d = (z[..., :5] - 6.2).masked_fill(~live[..., None], -90.0).logsumexp(3)
        a = (j[..., 5:10] - 5.6).masked_fill(~valid[..., None], -90.0)
        death = d.logsumexp(-1, keepdim=True)
        assist = a.logsumexp(-1)
        active = match[..., :5] + match[..., 5:]
        both = (z[..., 10:12] * active[..., None]).sum(3, keepdim=True) + j[..., 12:14]
        if self.key == "independent":
            both = both * 0
        if self.key == "direct":
            first = both[..., 1]
            aux = None
        else:
            da = d.log_softmax(-1)
            aa = a.log_softmax(-1)
            prob = ((aa.exp() @ self.order) * da.exp().unsqueeze(3)).sum(-1)
            first = torch.logit(prob, eps=1e-6) + both[..., 1]
            aux = torch.cat([da, aa.flatten(3)], 3)
        joint = assist + death + both[..., 0]
        logits = torch.stack([assist, joint + F.logsigmoid(first), joint + F.logsigmoid(-first)], 4)
        total = F.pad(torch.cat([logits.flatten(3), death], 3), (0, 1))
        return total.log_softmax(-1), aux


def fit(x, live, match, y, clock, tr, te, seed, key):
    torch.manual_seed(seed)
    net = Relay(len(tr), x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, t = net(x[h], live[h], match[h])
        loss = -(l * y[h]).sum()
        if t is not None:
            loss -= 0.5 * (t * clock[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        return predict(net, x, live, match, te)


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    j, match = choose(z, b, kit)
    actual, clock, *_ = events(z, j, match)
    save["threat"] = j[m]
    print("events", actual[m].sum((0, 1)), flush=True)
    y = tensor(actual)
    t = tensor(clock)
    live = tensor(mask)
    pairs = tensor(match)
    digest = sha256()
    for key in MAIN + TEST:
        if key == "old":
            from augitescale16 import augment, extras, grid

            x = tensor(np.concatenate([grid(z, b, "flat", extras(z, b)), augment(z, b, "stale", kit)], 3))
        else:
            x = inputs(z, b, kit, key if key in TEST else "flat")
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = (
                torch.stack([fit(x, live, pairs, y, t, tr, te & m[None], seed, key) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            q *= match[m].sum(2, keepdims=True)
            np.testing.assert_allclose(q.sum(2), match[m].sum(2), atol=2e-6)
            allowed = match[m] @ mask[m].astype("f") * (1 - SELF)
            assert (q[:, :, :15].reshape(-1, 10, 5, 3).sum(3)[allowed == 0] < 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            print(s, key, round(time.monotonic() - start, 2), ((q - actual[m]) ** 2).sum((1, 2)).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
