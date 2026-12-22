"""Crocidolite. Who finishes each victim and survives the reply?

For each living recipient predict the first source of nonlethal
opposing gun damage and total severity, or the actual gun killer
and whether that killer dies by any cause from the kill tick to
96 ticks later or round end. As in Akaganeite, the victim window
ends at the initial kill plus 96 ticks or round end. Both sides
can lose multiple players. Use 21 scored outcomes per recipient.

Stage predicts first source with severity, then who delivers the
kill given the first source, then the finisher's fate. Integrate
every path at prediction. Tied first sources share credit. Flat
normalizes the same 61 paths jointly. Independent removes the
same-shooter logit in Stage. Direct learns the 21 outcomes with
no lethal first-source target. All share the cell encoder, legal
participants and feature set. Controls alter inputs to Stage.
Keep packed results for comparing route and outcome predictions.
Development spectator forecasts only.
"""

import time
from hashlib import sha256

import numpy as np
from akaganeiteinjury16 import (
    BATCH,
    CACHE,
    EDGES,
    OUT,
    SEEDS,
    STEPS,
    F,
    bank,
    development,
    groups,
    injury,
    local,
    read,
    tensor,
    times,
    torch,
    window,
)
from lepidocrociteopponent16 import extras, grid

FILE = CACHE / "crocidolitefinish-paths-local.npz"
MAIN = ("stage", "direct", "flat")
TEST = ("independent", "wrong", "stale", "borrow", "mute", "empty")


def targets(z):
    harm, _, _ = injury(z)
    lag = times(z)[:, 1, EDGES]
    death = lag < 999
    assert (death.sum(2) <= 1).all()
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 192)
    _, t, _, j, _, kind, _ = e.T
    fallen = (kind == 1) & (j >= 0)
    end = np.full(harm.shape[:2], 999)
    np.minimum.at(end, (a[fallen], j[fallen]), (t - z["tick"][a])[fallen])
    end = end[np.arange(len(end))[:, None], local(z)]
    np.testing.assert_array_equal(end[death.any(2)], lag[death])
    killer = np.arange(5) + (np.arange(10)[:, None] < 5) * 5
    reply = end[:, killer]
    assert (reply[death] >= lag[death]).all()
    risk = reply <= lag + 96
    final = death[..., None] * np.stack([~risk, risk], 3)
    first = harm[:, :, :15].reshape(-1, 10, 5, 3)
    route = first[:, :, :, 2, None, None] * final[:, :, None]
    prefix = first[:, :, :, :2].reshape(-1, 10, 10)
    joint = np.concatenate([prefix, route.reshape(-1, 10, 50), harm[:, :, 15:]], 2)
    np.testing.assert_allclose(joint.sum(2), 1, atol=1e-6)
    return joint, lag, reply


def pack(q):
    path = q[:, :, 10:60].reshape(-1, 10, 5, 5, 2)
    total = path.sum(2)
    same = (path * np.eye(5, dtype="f")[None, None, :, :, None]).sum(2)
    return np.concatenate(
        [q[:, :, :10], total.reshape(-1, 10, 10), q[:, :, 60:], (total - same).reshape(-1, 10, 10)], 2
    )


class Finish(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 40, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = layer(40, 14, 0.45)
        self.base = tensor(np.array([-1.0, -1.75, -0.55], "f"))
        self.same = tensor(np.eye(5, dtype="f"))
        self.key = key

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 7)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (z[..., 0] - 3.8).masked_fill(~live, -90.0)
        scores = raw[..., None] + z[..., 1:4] + self.base
        reply = F.pad((z[..., 6] - 1.7).unsqueeze(-1), (1, 0))
        if self.key == "direct":
            terminal = scores[..., 2, None] + reply
            return F.pad(torch.cat([scores[..., :2].flatten(3), terminal.flatten(3)], 3), (0, 1)).log_softmax(-1)
        to = z[..., 4].masked_fill(~live, -90.0)
        repeat = (3.5 + z[..., 5]) * float(self.key != "independent")
        route = to[..., None, :] + self.same * repeat[..., None, :]
        if self.key == "flat":
            path = scores[..., 2, None, None] + route[..., None] - 3.5 + reply.unsqueeze(3)
            return F.pad(torch.cat([scores[..., :2].flatten(3), path.flatten(3)], 3), (0, 1)).log_softmax(-1)
        p = F.pad(scores.flatten(3), (0, 1)).log_softmax(-1)
        start = p[..., :15].view(n, t, 10, 5, 3)
        path = start[..., 2, None, None] + route.log_softmax(-1).unsqueeze(-1) + reply.log_softmax(-1).unsqueeze(3)
        return torch.cat([start[..., :2].flatten(3), path.flatten(3), p[..., 15:]], 3)


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Finish(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h])
        loss = -(l * y[h]).sum(-1)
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
        p = torch.cat([net(x[h], live[h]).exp() for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    joint, _, _ = targets(z)
    actual = pack(joint)[:, :, :21]
    b = bank(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    for key in MAIN + TEST:
        x = tensor(grid(z, b, key, extra))
        y = tensor(actual if key == "direct" else joint)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            if key != "direct":
                q = pack(q)
            p = q[:, :, :21]
            np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
            assert (p[:, :, :20].reshape(-1, 10, 2, 5, 2).sum((2, 4))[~mask] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            h = z["dt"] == 16
            cost = ((p - actual) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost[h].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
