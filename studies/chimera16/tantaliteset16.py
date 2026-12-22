"""Tantalite. Joint survival through five seconds, development only.

Enumerate all 1,024 subsets of the ten players. Predict a potential
for each new death by pooling the five rival lanes. For every T and
CT pair, learn a second potential if both die. Exclude players already
dead. Normalize exactly and fit the realized set with log loss. The
matched independent model drops the pair interaction. Replay of the
same actions with the extra geometry masked or actions assigned to
teammates is a control. Primary test is the strict summed Brier over
casualty sets, joint against independent. Margins, death counts and
round forecasts are secondary. Held outcomes enter scoring only.
"""

import time
from hashlib import sha256

import numpy as np
from smithsonitefire16 import SEEDS, A, B, F, groups, tensor, torch
from smithsonitescore16 import gather
from tantalitebank16 import OUT, development, read
from tantalitefeatures16 import design, features
from tantaliteprice16 import BITS, IDS, labels
from tantaliteprice16 import FILE as PRICE

FILE = OUT / "tantaliteset-five-local.npz"
STEPS = 174
BATCH = 24


class Five(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.joint = key != "independent"

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.pair = layer(width, 40, 1.5)
        self.read = layer(40, 2, 0.45)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.score = tensor(np.c_[BITS, BITS[:, A[:25]] * BITS[:, B[:25]]].T.copy())

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.silu(x.flatten(1, 2) @ self.pair + self.bias)
        v = (F.dropout(h, 0.14, self.training) @ self.read).view(n, t, 2, 5, 5, 2)
        a = live.view(n, t, 2, 5)
        ok = a[..., None] & a.flip(2).unsqueeze(-2)
        # Each row is one potential casualty with five possible rivals.
        single = v[..., 0].masked_fill(~ok, -80.0).logsumexp(-1).flatten(2) - 3.1
        both = (v[:, :, 0, :, :, 1] + v[:, :, 1, :, :, 1].transpose(-2, -1)) * 0.5
        if not self.joint:
            both = both * 0
        weight = torch.cat([single, both.flatten(2)], -1)
        return weight @ self.score


def fit(x, live, truth, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Five(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = model(x[h], live[h])
        cost = F.cross_entropy(logits.flatten(0, 1), truth[h].flatten(), reduction="sum") / BATCH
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
            result.append(model(x[h], live[h]).softmax(-1))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def collapse(q, p):
    bit = tensor(BITS)
    ids = tensor(IDS)
    count = q @ tensor(np.eye(36, dtype="f")[IDS])
    slots = tensor(p["slot"].astype("f"))
    grid = tensor(p["offset"].astype("f"))[:, ids] + slots @ bit.T
    win = (grid.sigmoid() * q).sum(1)
    bycount = (count * tensor(p["count"].astype("f")).sigmoid()).sum(1)
    pair = bit[:, A[:25]] * bit[:, B[:25]]
    return torch.cat([count, q @ bit, q @ pair, win[:, None], bycount[:, None]], 1).cpu().numpy()


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, _ = labels(z)
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    prices = {s: gather(PRICE, save, s) for s in splits}
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    for key in ("joint", "independent", "path", "wrong", "mute", "rewind", "swapped"):
        x = design(f, key)
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in ("joint", "independent", "path"):
                continue
            start = time.monotonic()
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, truth, tr, te, key, seed) for seed in SEEDS]).mean(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            out = collapse(q, prices[s])
            torch.backends.cuda.matmul.allow_tf32 = True
            assert out.shape == (hold.sum(), 73) and np.isfinite(out).all()
            np.testing.assert_allclose(out[:, :36].sum(1), 1, atol=2.0e-6)
            assert (out[:, 36:46][~z["live"][hold]] < 1.0e-6).all()
            true = q[torch.arange(len(q), device="cuda"), truth[hold]]
            score = ((q * q).sum(1) + 1 - 2 * true).cpu().numpy()
            cross = -true.clamp_min(1.0e-25).log().cpu().numpy()
            digest.update(q.cpu().numpy().tobytes())
            save[s + "_" + key] = np.c_[out, score, cross]
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                round(float(score.mean()), 6),
                np.mean((out[:, 71] - z["win"][hold]) ** 2),
                flush=True,
            )
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
