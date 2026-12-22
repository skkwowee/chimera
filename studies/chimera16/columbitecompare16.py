"""Columbite. Direct contest or enumeration of player losses?

Directly fit the winner of the five-second exchange, maximizing
likelihood of gaining, tying or falling behind in net losses. A
separate head on the same lane weights fits the 15 possibilities
given by first killer side, trade and direction or no unique first
killer and direction. Fold over all rival lanes. Keep the earlier
two-second gun kill rule and 1.5 second return deadline. Compare
on the same clocks with the same 240 update budget as Reply's
conditional model. The preceding damage and kill forecast in Reply
was separately trained. No true future enters held predictions.
Also extend the set training period after observing Long. Development.
"""

import time
from hashlib import sha256

import numpy as np
from columbitebranch16 import GAIN, GROUP, match
from columbiteset16 import (
    BATCH,
    OUT,
    PRICE,
    SEEDS,
    F,
    Rival,
    design,
    development,
    features,
    gather,
    groups,
    labels,
    read,
    summary,
    tensor,
    torch,
)

FILE = OUT / "columbitecompare-race-local.npz"


class Sequence(torch.nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.pair = layer(width, 40, 1.5)
        self.read = layer(40, 8, 0.42)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.trade = tensor(np.array([False, True]))[:, None]
        self.mark = tensor(np.array([-5.4, -4.5, -3.9, -7.0, -5.8, -7.0], "f"))

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.silu(x.flatten(1, 2) @ self.pair + self.bias)
        scores = (F.dropout(h, 0.14, self.training) @ self.read).view(n, t, 2, 5, 5, 8)
        a = live.view(n, t, 2, 5)
        ok = a[..., None] & a.flip(2).unsqueeze(-2)
        raw = scores.masked_fill(~ok.unsqueeze(-1), -80.0)
        primary = (raw[..., :6].flatten(3, 4).logsumexp(3) + self.mark).view(n, t, 2, 2, 3)
        no_help = (a.flip(2).sum(-1) == 1)[..., None, None] & self.trade
        primary = primary.masked_fill(no_help, -80.0)
        sides = raw[..., 6:].flatten(3, 4).logsumexp(3)

        def gap(v, base):
            return torch.stack([v[:, :, 1] - base, torch.zeros_like(v[:, :, 0]), v[:, :, 0] - base], 2)

        return torch.cat(
            [
                primary[:, :, 0].flatten(2),
                primary[:, :, 1].flip(-1).flatten(2),
                gap(sides[:, :, :, 0], 4.3),
                gap(sides[:, :, :, 1], 3.75),
            ],
            2,
        )


def fit(x, live, truth, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    STEPS = dict(direct=240, deep=696, far=1044, fair=240)[key]
    model = Sequence(len(tr), x.shape[-1]) if key == "direct" else Rival(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = model(x[h], live[h])

        def ce(v, y=truth[h]):
            return F.cross_entropy(v.flatten(0, 1), y.flatten(), reduction="sum") / BATCH

        cost = ce(logits[:, :, :15]) + ce(logits[:, :, 15:], truth[h] % 3) if key == "direct" else ce(logits)
        cost.backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, p in zip(avg, model.parameters(), strict=True):
                    v.add_(p)
    model.eval()
    with torch.no_grad():
        for v, p in zip(avg, model.parameters(), strict=True):
            p.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        result = []
        for h in ix.split(80, 1):
            q = model(x[h], live[h])
            q = torch.cat([q[:, :, :15].softmax(-1), q[:, :, 15:].softmax(-1)], 2) if key == "direct" else q.softmax(-1)
            result.append(q)
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, _ = labels(z)
    seq = tensor(3 * GROUP[match(z)] + GAIN[idx].argmax(1))
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    prices = {s: gather(PRICE, save, s) for s in splits}
    digest = sha256()
    x = design({k: tensor(v) for k, v in features(z)}, "common")
    for key in ("direct", "fair", "deep", "far"):
        for s, (tr, take) in splits.items():
            if s != "strict" and key == "far":
                continue
            start = time.monotonic()
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            target = seq if key == "direct" else truth
            q = torch.stack([fit(x, live, target, tr, te, key, seed) for seed in SEEDS]).mean(0)
            if key == "direct":
                out = q.cpu().numpy()
                np.testing.assert_allclose(out[:, :15].sum(1), 1, atol=1.0e-6)
                np.testing.assert_allclose(out[:, 15:].sum(1), 1, atol=1.0e-6)
                cost = ((out[:, 15:] - GAIN[idx[hold]]) ** 2).sum(1).mean()
            else:
                out = summary(q, prices[s], truth[hold], z["live"][hold])
                cost = out[:, 73].mean()
            digest.update(q.cpu().numpy().tobytes())
            save[s + "_" + key] = out
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                cost,
                ((out[:, 71] - z["win"][hold]) ** 2).mean() if key != "direct" else "",
                flush=True,
            )
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
