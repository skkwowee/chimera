"""Maghemite. Does a firing sequence sharpen trade forecasts?

Use the Ramsdellite quiet-gun pool at every preplant checkpoint.
Forecast the first firing rival, the first rival damaging the killer,
then the first rival trading the killer. Include the 250 ms bin
and allow no event in each race. Learn transition adjustments for
same actor, time gap and previous event missing. Allow inconsistent
orderings for imperfect demo records. Each next distribution also
has access to the scene. During training choose one tied parent per
seed, train to fractional target labels. At evaluation integrate
every branch inside each seed. Compare direct, only conditioning
trade on damage, conditioning without actor or without timing, and
scene controls. No subsequent actions in the features. Dev only.
"""

import time
from hashlib import sha256

import numpy as np
from ramsdelliteonset16 import CACHE, SEEDS, development, features, groups, labels, read, tensor, torch, truth
from ramsdellitetime16 import BATCH, STEPS, F

FILE = CACHE / "maghemitechain-sequence-local.npz"
MAIN = ("chain", "direct", "damage")
TEST = ("who", "when", "swapped", "muted", "previous", "isolated")


def transitions(key):
    p = np.arange(31)[:, None]
    c = np.arange(30)[None]
    same = p % 5 == c % 5
    delay = c // 5 - p // 5
    bias = np.array([[-3.8, -2.6, -0.75, -0.9, 3.2, 1.35, -4.7], [-4.0, -2.1, 0.15, -0.6, 4.9, 2.0, -6.0]], "f")
    if key == "who":
        code = np.where(same, 4, 2) + np.zeros_like(delay)
        bias[:, 4] = [1.9, 3.2]
    elif key == "when":
        code = np.where(delay < 0, 0, np.where(delay == 0, 4, 5))
    else:
        code = 3 * same + np.where(delay < 0, 0, np.where(delay == 0, 1, 2))
    codes = np.where(p == 30, 6, code)
    return bias, codes


class Clock(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.encode = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.head = layer(48, 21, 0.38)
        self.scale = tensor(np.array([-2.5, -4.0, -4.6], "f"))[:, None, None]

        bias, codes = transitions(key)
        self.offset = torch.nn.Parameter(tensor(np.broadcast_to(bias, (n, 2, 7)).copy()))
        self.codes = tensor(codes.astype("int64"))
        self.idx = tensor(np.arange(n))[:, None, None]
        self.branch = tensor(np.arange(2))
        self.enabled = tensor(np.array([key not in ("damage", "direct"), key != "direct"], "f"))[:, None, None]

    def forward(self, x, live, span, observed=None):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.encode + self.bias), 0.16, self.training)
        v = (h @ self.head).view(n, t, 5, 3, 7).permute(0, 1, 3, 4, 2)
        u = v[:, :, :, :1] + self.scale + v[:, :, :, 1:] + span[:, :, None, :, None]
        scores = F.pad(u.masked_fill(~live[:, :, None, None, :], -90.0).flatten(3), (0, 1))
        change = F.pad(self.offset[:, :, self.codes] * self.enabled, (0, 1))
        if observed is not None:
            add = change[self.idx, self.branch, observed]
            return torch.cat([scores[:, :, :1], scores[:, :, 1:] + add], 2).log_softmax(-1)
        mass = scores[:, :, 0].softmax(-1)
        out = [mass]
        for j in range(2):
            prob = (scores[:, :, j + 1, None, :] + change[:, None, j]).softmax(-1)
            mass = (prob * mass.unsqueeze(-1)).sum(-2)
            out.append(mass)
        return torch.stack(out, 2)


def fit(x, live, span, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Clock(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    parent = (y[:, :2] * (1 + torch.rand_like(y[:, :2]))).argmax(-1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], span[h], parent[h])
        cost = -(l * y[h]).sum(-1)
        aux = 0.65
        loss = cost[:, :, 2] + aux * cost[:, :, :2].sum(2)
        (loss.sum() / BATCH).backward()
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
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        p = torch.cat([net(x[h], live[h], span[h]) for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    eligible, times = labels(z)
    target = truth(times)
    span = ((96 - z["age"][:, None]) / 16 - np.arange(6)).clip(0, 1)
    assert (target[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 3))[span == 0] == 0).all()
    weights = tensor(np.where(span > 0, np.log(span.clip(0.001)), -90.0).astype("f"))
    y = tensor(target)
    live = tensor(eligible)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x = tensor(features(z, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            a = tr & eligible.any(1)
            q = torch.stack([fit(x, live, weights, y, a, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            slots = q[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 2))
            assert (slots[~eligible] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((q - target) ** 2).sum(2)
            print(
                s, key, round(time.monotonic() - start, 2), cost[(z["dt"] == 16) & eligible.any(1)].mean(0), flush=True
            )
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
