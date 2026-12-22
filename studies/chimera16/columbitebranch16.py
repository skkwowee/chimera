"""Columbite. From first gun death and reply to the full casualty set.

There are 100 ordered gun-kill and trade outcomes plus no unique first
gun kill in two seconds. Estimate the five-second set conditional on
each branch. Training uses the observed branch only within train folds.
Every held forecast mixes all branches using Tantalite's held predictions.
A traded shooter and the victim must die by the five second deadline.
Every other player remains eligible. Trade requires another live ally.

For each of the ten people, condition their risk on the specific rival
who kills, gets traded or dies first. The first killer has their own
term for danger beyond the trade window. Compare a model without the
role terms of third parties, one with no joint terms, and one that
uses only the support restriction on the loss set. Integrate full sets
before summarizing the lead. No inference about actual perception.
Development only.
"""

import time
from hashlib import sha256

import numpy as np
from columbiteset16 import (
    BATCH,
    BITS,
    OUT,
    PRICE,
    SEEDS,
    A,
    B,
    F,
    design,
    development,
    features,
    gather,
    groups,
    read,
    summary,
    tensor,
    torch,
)
from smithsonitescore16 import complete, legal
from tantalitefire16 import FILE as FIRE
from tantaliteprice16 import IDS, labels, match

FILE = OUT / "columbitebranch-third-local.npz"
STEPS = 240
SRC = np.r_[np.repeat(A, 2), -1]
DST = np.r_[np.repeat(B, 2), -1]
TRADE = np.arange(101) % 2 == 1
FALL = (DST[:, None] == np.arange(10)) | ((SRC[:, None] == np.arange(10)) & TRADE[:, None])
GROUP = np.where(SRC >= 0, 2 * (SRC // 5) + TRADE, 4)
DIFF = np.arange(36) % 6 - np.arange(36) // 6
GAIN = np.eye(3, dtype="f")[np.sign(DIFF[IDS]) + 1]
BASE = ("reply", "roles")
TEST = ("hard", "single", "rewind", "mute")


def gates(key):
    # Each row in the model is a possible loss. For each rival ask
    # whether the rival made the first kill, was traded or died first.
    shooter = SRC[:, None] == B
    target = DST[:, None] == B
    rival = np.stack([shooter & ~TRADE[:, None], shooter & TRADE[:, None], target], 2)
    if key == "roles":
        rival[:] = False
    own = (SRC[:, None] == A) & target & ~TRADE[:, None]
    g = np.concatenate([rival, own[:, :, None]], 2)
    if key == "hard":
        g[:] = False
    return g.astype("f").reshape(101, 10, 20)


class Reply(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.pair = layer(width, 40, 1.5)
        self.read = layer(40, 6, 0.42)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.score = tensor(np.c_[BITS, BITS[:, A[:25]] * BITS[:, B[:25]]].T.copy())
        self.hook = tensor(gates(key))
        self.penalty = tensor(np.where((FALL.astype("f") @ (1 - BITS).T) > 0, -150.0, 0.0).astype("f"))

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.silu(x.flatten(1, 2) @ self.pair + self.bias)
        v = (F.dropout(h, 0.14, self.training) @ self.read).view(n, t, 2, 5, 5, 6)
        a = live.view(n, t, 2, 5)
        ok = a[..., None] & a.flip(2).unsqueeze(-2)
        single = v[..., 0].masked_fill(~ok, -85.0).logsumexp(-1).flatten(2) - 3.1
        both = (v[:, :, 0, :, :, 1] + v[:, :, 1, :, :, 1].transpose(-2, -1)) * 0.5
        if self.key == "single":
            both = both * 0
        base = torch.cat([single, both.flatten(2)], -1) @ self.score
        return base, v[..., 2:].reshape(n, t, 10, 20)

    def train_branch(self, x, live, event):
        base, r = self(x, live)
        plus = (r * self.hook[event]).sum(-1)
        return base + plus @ self.score[:10] + self.penalty[event]


def fit(x, live, truth, ev, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Reply(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = model.train_branch(x[h], live[h], ev[h])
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
        for h in ix.split(128, 1):
            base, r = model(x[h], live[h])
            result.append(torch.cat([base, r.flatten(2)], -1))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def predict(states, prob, key):
    # Integrate every branch, leaving infeasible events at zero weight.
    hook = tensor(gates(key))
    ok = tensor((FALL.astype("f") @ (1 - BITS).T) == 0)
    bit = tensor(BITS.T.copy())
    group = tensor(np.eye(5, dtype="f")[GROUP])
    gain = tensor(GAIN)
    out = []
    detail = []
    for u, p in zip(states.split(192, 1), prob.split(192), strict=True):
        n = p.shape[0]
        base = u[:, :, :1024]
        role = u[:, :, 1024:].view(len(states), n, 10, 20)
        odds = (role.unsqueeze(2) * hook).sum(-1)
        score = (base.unsqueeze(2) + odds @ bit).masked_fill(~ok, -1.0e4)
        q = score.softmax(-1).mean(0)
        out.append((p.unsqueeze(1) @ q).squeeze(1))
        detail.append((group.T @ ((q @ gain) * p[:, :, None])).flatten(1))
    return torch.cat(out), torch.cat(detail).cpu().numpy()


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, _ = labels(z)
    ev = match(z)
    assert (BITS[idx] >= FALL[ev]).all()
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    sample = dict(**save, live=z["live"][hold])
    prices = {s: gather(PRICE, save, s) for s in splits}
    prob = {}
    for s in splits:
        v = gather(FIRE, save, s)["full"]
        prob[s] = {}
        for head, j in [("direct", 1), ("stage", 3)]:
            p = complete(legal(sample, v[:, :, j : j + 2])).clip(0)
            prob[s][head] = tensor((p / p.sum(1, keepdims=True)).astype("f"))
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    for key in BASE + TEST:
        x = design(f, key)
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in BASE:
                continue
            start = time.monotonic()
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            pars = torch.stack([fit(x, live, truth, tensor(ev), tr, te, key, seed) for seed in SEEDS])
            for name, pr in prob[s].items():
                if name == "stage" and key != "reply":
                    continue
                torch.backends.cuda.matmul.allow_tf32 = False
                q, detail = predict(pars, pr, key)
                out = summary(q, prices[s], truth[hold], z["live"][hold])
                digest.update(q.cpu().numpy().tobytes())
                np.testing.assert_allclose(
                    detail.reshape(-1, 5, 3).sum(2), pr.cpu().numpy() @ np.eye(5)[GROUP], atol=3.0e-6
                )
                np.testing.assert_allclose(
                    detail.reshape(-1, 5, 3).sum(1), out[:, :36] @ np.eye(3)[np.sign(DIFF) + 1], atol=3.0e-6
                )
                tag = key if name == "direct" else "stage"
                save[s + "_" + tag] = np.c_[out, detail]
                print(
                    s,
                    tag,
                    round(time.monotonic() - start, 2),
                    float(out[:, 73].mean()),
                    np.mean((out[:, 71] - z["win"][hold]) ** 2),
                    flush=True,
                )
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
