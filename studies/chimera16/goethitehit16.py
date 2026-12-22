"""Goethite. Is the first player to answer a loss also the trader?

Learn a distribution of allied counterfire after a hypothetical gun
kill. Hit uses the first ally to damage the killer in the next 96
ticks. Shot chooses the first ally to fire at all. Simultaneous
allies share the no-unique-response category. The trader can be the
same player, another teammate or absent. Also forecast the trader's
survival past another 96 ticks or round end. Direct predicts trade
identity and survival without conditioning on a response. Every held
prediction considers all 50 ordered first deaths. Training examples
require an observed death. The compared models share the same external
distribution over the first death. No plan or perception is observed.
Development only. Run after goethitechain16.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitebank16 import window
from braunitestage16 import OUT
from goethitechain16 import (
    BATCH,
    CACHE,
    OTHER,
    SEEDS,
    F,
    design,
    development,
    features,
    groups,
    outcomes,
    read,
    tensor,
    torch,
)

FILE = CACHE / "goethitehit-follower-local.npz"
STEPS = 230


def response(z):
    n = len(z["r"])
    ready = np.flatnonzero(z["src"] >= 0)
    with np.load(OUT / "popfire-local.npz") as f:
        sub, e = window(f["events"], z["r"][ready], z["tick"][ready] + z["kill_lag"][ready], 96)
    a = ready[sub]
    _, t, i, j, g, k, h = e.T
    good = (g == 1) & (i >= 0) & (i // 5 == z["dst"][a] // 5) & (i != z["dst"][a]) & z["live"][a, i]
    times = {}
    for name, test in [("hit", (k == 0) & (h > 0) & (j == z["src"][a])), ("shot", k == 2)]:
        take = good & test
        tick = np.full((n, 5), 10**8)
        np.minimum.at(tick, (a[take], i[take] % 5), t[take])
        first = tick == tick.min(1, keepdims=True)
        times[name] = np.where(first.sum(1) == 1, first.argmax(1), 5)
    return times


class Follow(torch.nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def weight(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.hidden = weight(width, 40, 1.4)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.head = weight(40, 19, 0.36)
        self.friend = tensor(OTHER)
        self.same = tensor(np.eye(6, 5, dtype=bool))
        self.offset = tensor(np.array([[-4.2, -6.0], [0.2, -1.65], [-3.4, -5.2], [-3.1, -4.9]], "f"))

    def forward(self, x, ok):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.hidden + self.bias), 0.18, self.training)
        v = (h @ self.head).view(n, t, 5, 19)
        valid = ok[:, :, None, :] & self.friend
        affinity = 0.42 * (v[..., 9:14].tanh() @ v[..., 14:].tanh().transpose(-2, -1))
        reply = (v[..., 0].unsqueeze(2) + affinity - 2.4).masked_fill(~valid, -80.0)
        answers = v[..., 1:9].reshape(n, t, 5, 4, 2) + self.offset

        def branches(i):
            score = answers[:, :, :, i, :].unsqueeze(2) + affinity[..., None]
            return F.pad(score.masked_fill(~valid[..., None], -80.0).flatten(-2), (0, 1))

        rest, same, other, direct = [branches(i) for i in range(4)]
        return F.pad(reply, (0, 1)), rest, same, other, direct

    def trainloss(self, x, ok, who, answer, code, key):
        a, b, c, d, e = self(x, ok)

        def take(v):
            return v.gather(2, who[..., None, None].expand(-1, -1, 1, v.shape[-1])).squeeze(2)

        score = take(e)
        aux = 0.0
        if key != "direct":
            prior = take(a)
            aux = F.cross_entropy(prior.flatten(0, 1), answer.flatten(), reduction="sum")
            mask = F.pad(self.same[answer].repeat_interleave(2, -1), (0, 1))
            score = torch.where(answer[..., None] == 5, take(b), torch.where(mask, take(c), take(d)))
        return aux + F.cross_entropy(score.flatten(0, 1), code.flatten(), reduction="sum")

    def predict(self, x, ok, key):
        a, b, c, d, e = self(x, ok)
        if key == "direct":
            return e.softmax(-1)
        same = F.pad(self.same.repeat_interleave(2, -1), (0, 1))
        over = torch.where(same[:5], c.unsqueeze(3), d.unsqueeze(3)).softmax(-1)
        p = a.softmax(-1)
        law = p[:, :, :, 5:] * b.softmax(-1) + (p[:, :, :, :5, None] * over).sum(3)
        return torch.cat([law, p], -1)


def fit(x, valid, y, hit, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Follow(len(tr), x.shape[-1])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.35, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    x = x.unflatten(1, (10, 5))
    valid = valid.unflatten(1, (10, 5))
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        k = y[h] // 55
        loss = net.trainloss(x[h, k], valid[h, k], (y[h] // 11) % 5, hit[h], y[h] % 11, key)
        (loss / BATCH).backward()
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
        out = []
        for h in ix.split(36, 1):
            q = net.predict(x[h].flatten(1, 2), valid[h].flatten(1, 2), key)
            out.append(q.view(len(tr), h.shape[1], 50, -1))
        return torch.cat(out, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx = outcomes(z)
    y = tensor(idx)
    from aragonitefeatures16 import B

    valid = tensor(z["live"][:, B])
    responses = response(z)
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    for key in ("hit", "direct", "shot", "rewind", "swapped", "wrong", "mute", "path", "short"):
        x = design(f, key)
        hit = tensor(responses["shot" if key == "shot" else "hit"])
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in ("hit", "direct", "shot"):
                continue
            te = take & hold
            tr = tr & (idx < 550)
            if key == "short":
                tr = tr & (z["kill_lag"] <= 32)
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            q = torch.stack([fit(x, valid, y, hit, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q[:, :, :11].sum(2), 1, atol=2.0e-6)
            if key != "direct":
                np.testing.assert_allclose(q[:, :, 11:].sum(2), 1, atol=2.0e-6)
            digest.update(q.tobytes())
            save[s + "_" + key] = q if key in ("hit", "shot") else q[:, :, :11].copy()
            print(s, key, round(time.monotonic() - start, 2), q.shape, flush=True)
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
