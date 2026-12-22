"""Hausmannite. What changes in the first half second after a kill?

Use a shared competitor encoder on the living rivals. Predict the
next damage exchange with the killer, including direction, or no
unique pair by kill +96 ticks. Integrate over that choice to predict
a further kill by the shooter and who trades them, crossed with
trader survival for another 96 ticks or round end. Direct fits the
same 22 outcomes without the exchange conditioning. Multi also fits
the first damage target, without using it as a branch.

Frozen retains the initial geometry, actions and resources. Every
model gets time since the initial kill and the current eligibility
mask. Compare at each time on the exact same instances. There is
no requirement for an earlier look to have a later observation.
Closing off held series, future targets enter only scoring. This
is a development spectator test, not an observation of perception.
"""

import time
from hashlib import sha256

import numpy as np
from braunitestage16 import SEEDS, F, development, groups, tensor, torch
from hausmannitebank16 import CACHE, read

FILE = CACHE / "hausmannitegate-trade-local.npz"
MAIN = ("stage", "direct", "frozen", "multi")
EXTRA = ("oppose", "swapped", "previous", "muted", "lines", "isolated", "rival", "shooter", "short")
BATCH = 36
STEPS = 276


def outcomes(z):
    code = np.where(z["trader"] == 5, 10, 2 * z["trader"] + (z["safe"] == 5))
    trade = code < 10
    assert (trade == (z["trade"] < 999)).all()
    assert (z["live"][np.where(trade)[0], code[trade] // 2]).all()
    return (code + 11 * z["double"]).astype("int64")


def features(z, key):
    n = len(z["r"])
    h = z["anchor"] if key == "frozen" else slice(None)
    base = z["base"][h].copy()
    # Avoid an arbitrary age scale beyond the initial eight ticks.
    base[:, :, 0] = z["age"][:, None] / 40.0
    parts = dict(
        oppose=("reverse", "back"),
        swapped=("wrong", "shift"),
        previous=("stale", "older"),
        rival=("rival", "support"),
        shooter=("shooter", "support"),
        lines=("static", "near"),
    )
    d, other = parts.get(key, ("motion", "support"))
    duel = z["audio"][h].copy()
    replace = z[d][h]
    duel[:, :, : z["motion"].shape[2]] = 0
    duel[:, :, : replace.shape[2]] = replace
    if key == "muted":
        duel[:, :, z["motion"].shape[2] :] = 0
    side = z["support"][h].copy()
    side[:] = 0
    v = z["quiet" if key == "muted" else other][h]
    if key != "isolated":
        side[:, :, : v.shape[2]] = v
    ctx = np.broadcast_to(z["compact"][h, None], (n, 5, z["compact"].shape[1])).copy()
    ctx[:, :, 0] = base[:, :, 0]
    # Fixed hand units. No statistics of evaluation games.
    base[:, :, 3] /= 6
    base[:, :, 9] /= 5
    base[:, :, 28] /= 5
    ctx /= 3
    x = np.concatenate([base, ctx, duel, side], 2)
    assert np.isfinite(x).all()
    return x.clip(-4, 4) * z["live"][:, :, None]


class Contest(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.encode = layer(width, 48, 1.6)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.head = layer(48, 16, 0.38)
        self.side = tensor(np.r_[np.arange(10) % 2, 2])
        self.same = tensor((np.arange(11) // 2)[:, None] == np.arange(5))
        self.base = tensor(np.array([-3.7, -5.7, -6.1, -8.1], "f"))
        # Conditional offsets by first hit direction and whether
        # the candidate is the same as the first rival.
        start = tensor(
            np.array(
                [
                    [[0.0, 0.0, 0.0, 0.0], [3.7, 3.7, 3.7, 3.7]],
                    [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]],
                    [[-2.0, -2.0, -2.0, -2.0], [0, 0, 0, 0]],
                ],
                "f",
            )
        )
        self.effect = torch.nn.Parameter(start[None].repeat(n, 1, 1, 1))
        self.bonus = torch.nn.Parameter(tensor(np.array([0.0, 2.0, -2.0], "f"))[None].repeat(n, 1))

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.encode + self.bias), 0.16, self.training)
        v = (h @ self.head).view(n, t, 5, 16)
        first = F.pad((v[..., :2] - 3.5).masked_fill(~live[..., None], -80.0).flatten(2), (0, 1))
        raw = v[..., 2:6] + self.base
        multi = v[..., 6].masked_fill(~live, -80.0).logsumexp(2) - 4.3
        if self.key in ("direct", "multi"):
            val = raw.unsqueeze(2)
            twice = multi.unsqueeze(2)
        else:
            shift = self.effect[:, self.side[:, None], self.same.long()]
            extra = v[..., 7:15].view(n, t, 5, 2, 4).transpose(2, 3)
            own = F.pad(
                extra.repeat_interleave(5, 2).view(n, t, 2, 5, 5, 4).transpose(2, 3).flatten(2, 3), (0, 0, 0, 0, 0, 1)
            )
            val = raw.unsqueeze(2) + shift[:, None] + own * self.same[None, None, :, :, None]
            twice = (
                multi[:, :, None]
                + self.bonus[:, self.side][:, None]
                + F.pad(v[..., 15].repeat_interleave(2, 2), (0, 1))
            )
        val = val.masked_fill(~live[:, :, None, :, None], -80.0)
        none = torch.zeros_like(twice)
        return first, torch.cat(
            [val[..., :2].flatten(3), none[..., None], val[..., 2:].flatten(3), twice[..., None]], 3
        )

    def loss(self, x, live, y, first):
        p, q = self(x, live)
        raw = q.squeeze(2) if q.shape[2] == 1 else q.gather(2, first[..., None, None].expand(-1, -1, 1, 22)).squeeze(2)
        cost = F.cross_entropy(raw.flatten(0, 1), y.flatten(), reduction="sum")
        if self.key != "direct":
            cost = cost + F.cross_entropy(p.flatten(0, 1), first.flatten(), reduction="sum")
        return cost

    def predict(self, x, live):
        p, q = self(x, live)
        p = p.softmax(-1)
        out = q.softmax(-1)
        value = out.squeeze(2) if out.shape[2] == 1 else (out * p[..., None]).sum(2)
        return torch.cat([value, p], 2)


def fit(x, live, y, first, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Contest(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        (net.loss(x[h], live[h], y[h], first[h]) / BATCH).backward()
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
        p = torch.cat([net.predict(x[h], live[h]) for h in ix.split(100, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx = outcomes(z)
    truth = tensor(idx)
    first = tensor(z["first"])
    live = tensor(z["live"])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + EXTRA:
        x = tensor(features(z, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            a = tr if key != "short" else tr & (z["dt"] == 0)
            q = torch.stack([fit(x, live, truth, first, a, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q[:, :22].sum(1), 1, atol=2.0e-6)
            assert (q[:, :22].reshape(-1, 2, 11).sum(1)[:, :10].reshape(-1, 5, 2)[~z["live"]] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q if key != "direct" else q[:, :22]
            cost = 1 - 2 * q[np.arange(len(idx)), idx] + (q[:, :22] ** 2).sum(1)
            print(s, key, round(time.monotonic() - start, 2), cost.mean(), cost[z["dt"] == 0].mean(), flush=True)
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
