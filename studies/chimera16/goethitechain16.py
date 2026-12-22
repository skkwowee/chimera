"""Goethite. Who trades the first gun kill and survives the next 96 ticks?

Development only. From each preplant wound clock, predict the first
unique gun kill within two seconds. Then choose one of the victim's
living allies to trade the killer by kill +96 ticks or nobody. Separate
subsequent death within another 96 ticks of the trade (any cause).
Stop at round end. A response may follow other shots or deaths.

Shared matchup weights score the 50 possible ordered deaths, the
helper against that particular opponent, and competing risks from
the killer's four teammates. A low rank interaction links the initial
duel to each response. Chain normalizes over deaths and no kill, then
over possible responses. Direct normalizes once over the entire sequence.
Solo removes the explicit competing lane pool. Plain drops the duel
interaction. No held forecast uses realized future event identities.
Available geometry and reports are spectator proxies only.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitefeatures16 import B
from braunitestage16 import CACHE, SEEDS, F, design, development, features, groups, labels, read, tensor, torch

FILE = CACHE / "goethitechain-answers-local.npz"
MAIN = ("chain", "direct", "solo")
TEST = ("plain", "rewind", "wrong", "mute", "swapped", "path", "late")
STEPS = 248
BATCH = 24
SLOT = (B // 5)[:, None] * 5 + np.arange(5)
OTHER = np.arange(5)[:, None] != np.arange(5)


def outcomes(z):
    _, lag = labels(z)
    row = np.arange(len(lag))
    back = z["back"]
    trade = z["trade"]
    end = z["kill_lag"] + z["delay"]
    seen = z["src"] >= 0
    dead = lag[row, back.clip(0)]
    assert (end[trade] <= 224).all() and (dead[trade] > end[trade]).all()
    assert (trade == (back >= 0)).all() and (seen[trade]).all()
    assert (z["live"][row[trade], back[trade]]).all()
    assert ((back // 5 == z["dst"] // 5) & (back != z["dst"]))[trade].all()
    lost = trade & (dead <= end + 96)
    kill = z["src"] * 5 + z["dst"] % 5
    code = np.where(trade, 2 * (back % 5) + lost, 10)
    return np.where(seen, kill * 11 + code, 550).astype("int64")


class Support(torch.nn.Module):
    def __init__(self, n, width, k):
        super().__init__()
        self.key = k

        def weight(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.encoder = weight(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.read = weight(48, 17, 0.39)
        self.offset = tensor(np.array([-3.4, -5.1], "f"))
        self.friend = tensor(OTHER)

    def forward(self, x, live):
        n, t = x.shape[:2]
        a = live.reshape(n, t, 2, 5)
        valid = a[..., None] & a.flip(2).unsqueeze(-2)
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.encoder + self.bias), 0.14, self.training)
        v = (h @ self.read).view(n, t, 2, 5, 5, 17)
        kill = (v[..., 0] - 3.8).masked_fill(~valid, -80.0)
        # The last player index in this view is the proposed helper.
        # Sum over the other four possible killers and remove the
        # named killer's own contribution.
        danger = v[..., 3:5].tanh() * valid[..., None]
        others = danger.sum(3, keepdim=True) - danger
        if self.key == "solo":
            others = 0.0 * others
        helper = v[..., 1:3] + 0.4 * others
        left, right = v[..., 5:11].tanh(), v[..., 11:].tanh()
        cross = left @ right.transpose(-2, -1)
        scale = 0.0 if self.key == "plain" else 0.42
        joint = helper.unsqueeze(-3) + scale * cross[..., None] + self.offset
        good = valid.unsqueeze(-1) & valid.unsqueeze(-2) & self.friend
        joint = joint.masked_fill(~good[..., None], -80.0)
        return kill.flatten(2), F.pad(joint.reshape(n, t, 50, 10), (0, 1))

    def objective(self, x, live, y):
        a, b = self(x, live)
        if self.key == "direct":
            score = F.pad((b + a[..., None]).flatten(2), (0, 1))
            return F.cross_entropy(score.flatten(0, 1), y.flatten(), reduction="sum")
        i = y // 11
        cost = F.cross_entropy(F.pad(a, (0, 1)).flatten(0, 1), i.flatten(), reduction="sum")
        rows = b.gather(2, i.clamp_max(49)[..., None, None].expand(-1, -1, 1, 11)).squeeze(2)
        label = (y % 11).masked_fill(i == 50, -100)
        return cost + F.cross_entropy(rows.flatten(0, 1), label.flatten(), reduction="sum")

    def predict(self, x, live):
        a, b = self(x, live)
        if self.key == "direct":
            return F.pad((b + a[..., None]).flatten(2), (0, 1)).softmax(-1)
        law = F.pad(a, (0, 1)).softmax(-1)
        return torch.cat([(b.softmax(-1) * law[:, :, :50, None]).flatten(2), law[:, :, 50:]], 2)


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Support(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        (net.objective(x[h], live[h], y[h]) / BATCH).backward()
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
        p = torch.cat([net.predict(x[h], live[h]) for h in ix.split(64, 1)], 1)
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
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    valid = z["live"][hold][:, SLOT] & (B[:, None] != SLOT)
    y = idx[hold]
    print("held", len(y), np.bincount(y[y != 550] % 11), flush=True)
    for key in MAIN + TEST:
        x = design(f, key)
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            a = tr & hold if key == "late" else tr
            q = torch.stack([fit(x, live, truth, a, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(1), 1, atol=2.0e-6)
            law = q[:, :550].reshape(-1, 50, 11)
            assert (law[:, :, :10].reshape(-1, 50, 5, 2)[~valid] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = 1 - 2 * q[np.arange(len(y)), y] + (q * q).sum(1)
            print(
                s, key, round(time.monotonic() - start, 2), cost.mean(), law[:, :, :10].sum((1, 2)).mean(), flush=True
            )
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
