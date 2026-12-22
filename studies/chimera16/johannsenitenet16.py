"""Johannsenite. Which opponent will land or receive the next hit?

Development only. At a miss, consider all surviving rivals from the last
pose refreshed for deaths. Predict first gun damage given and taken, first
opposing kill and own death over the following second. Label the other
player in each event, breaking simultaneous ties by slot. Keep an extra
class for unattributed or absent players. Include actor-side win as an
additional binary task. Blind sums over identities during training.
Named supervises identities. Wrong rotates histories among live rivals
at test only. Old moves histories back 32 ticks. Mirror swaps incoming
and outgoing view features. Move adds old alignment and six-tick motion projections. Reverse
negates velocities at inference. Support adds other living friendly
players' pairwise aim, reports and injury history against each foe.
Direct fits the win head alone. No visibility or perception implied.
"""

import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from esseneiterisk16 import ROOT, F, tensor, torch
from petedunnitecue16 import development, e, forward, g, k, m

FILE = ROOT / "johannsenitenet-miss-local.npz"
STEPS = 400
BATCH = 128


def data(d):
    old, c, r, t, u, x, age, gap, alive, _, _, _, win, gone, live, _, stop = e.sample(d)
    idx = np.flatnonzero(~stop & live.any(1))
    r, t, u, x, age, gap, live, win, gone = (v[idx] for v in (r, t, u, x, age, gap, live, win, gone))
    x[:, :, 5][gone] = 0
    ix = np.arange(len(u))
    a = ix[:, None]
    foe = 5 * (u[:, None] < 5) + np.arange(5)
    ok = live[a, foe]
    own = u[:, None]
    stamp = 100 * r.astype(np.int64)[:, None]
    now = t[:, None]
    at = (stamp + own) * 10**7 + now
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tt, i, j, _, kind, _ = f["events"].T
    h = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 1)
    c["lethal"] = np.sort((100 * rr[h].astype(np.int64) + 10 * i[h] + j[h]) * 10**7 + tt[h])
    targets = []
    times = []
    for key, who, mode in (
        ("give", 10 * own + foe, "pair"),
        ("take", 10 * foe + own, "pair"),
        ("kill", 10 * own + foe, "lethal"),
        ("dead", 10 * foe + own, "lethal"),
    ):
        lag = forward(c, at[:, 0], key)
        v = forward(c, (stamp + who) * 10**7 + now, mode)
        match = (lag[:, None] == v) & ok
        targets.append(np.where(lag > 64, 0, np.where(match.any(1), match.argmax(1) + 1, 6)))
        times.append(lag)
    y = np.column_stack(targets)
    print("samples", len(u), "missing", (y == 6).sum(0), flush=True)
    p, v = k.position(x[:, None], 0)
    vec = p[a, foe] - p[a, own]
    dist = np.linalg.norm(vec, axis=2).clip(1)

    def aim(vec, direction):
        vec = vec.copy()
        vec[:, :, 2] -= 16
        angle = np.rad2deg(np.arccos(((vec * direction).sum(2) / np.linalg.norm(vec, axis=2).clip(1)).clip(-1, 1)))
        return [np.exp(-angle / s) for s in (1.5, 5, 18)] + [np.exp(-angle * dist / 1500)]

    pair = np.stack(
        aim(vec, v[a, own]) + aim(-vec, v[a, foe]) + [np.exp(-dist / 650), x[a, foe, 5] / 100, x[a, foe, 7] / 4500], 2
    )

    def lag(key, who, shift):
        tick = (stamp + who) * 10**7 + now - shift
        arr = c[key]
        pos = np.searchsorted(arr, tick) - 1
        return np.where(pos >= 0, tick - arr[pos.clip(0)], 999).clip(1, 999)

    def history(shift):
        lags = [
            lag(key, w, shift)
            for key, w in (
                ("shot", foe),
                ("give", foe),
                ("take", foe),
                ("kill", foe),
                ("pair", 10 * own + foe),
                ("pair", 10 * foe + own),
            )
        ]
        return np.stack([np.exp(-l / b) for l in lags for b in (6, 32)], 2)

    core = k.resources(u, x)
    aux = np.c_[core, m.featurize(x, u, age, gap, live)[:, 9:]]
    # Keep only actor and age variables, including gap times best alignment.
    actor = np.c_[aux, np.exp(-old["ages"][idx, :3] / 16)]
    hist = history(0)
    rank = ok.cumsum(1) - 1
    perm = np.argsort(~ok, axis=1, kind="stable")[a, (rank - 1) % ok.sum(1, keepdims=True)]

    def join(p, h):
        z = np.concatenate((p, h, np.broadcast_to(actor[:, None], (*ok.shape, actor.shape[1]))), 2)
        assert np.isfinite(z).all()
        return (z * ok[:, :, None]).astype("f")

    variants = dict(
        real=join(pair, hist),
        old=join(pair, history(32)),
        wrong=join(pair, hist[a, perm]),
        mirror=join(pair[:, :, [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10]], hist),
    )
    with np.load(m.OUT / "refugegrid-local.npz") as bank:
        clock = bank["r"] * 10**7 + bank["tick"]
        cutoff = r * 10**7 + t - age
        anchor = np.searchsorted(clock, r * 10**7 + t, side="right") - 1
        off = bank["off"]
        b = np.searchsorted(off, cutoff - clock[anchor] - 8, side="right") - 1
        dt = cutoff - clock[anchor] - off[b]
        past = bank["x"][anchor, b]
    valid = (b >= 0) & (dt >= 8) & (dt <= 24)
    pp, pv = k.position(past[:, None], 0)
    velocity = (p - pp) / dt.clip(1)[:, None, None]
    velocity *= ((np.linalg.norm(velocity, axis=2) < 6) & valid[:, None])[:, :, None]
    earlier = pp[a, foe] - pp[a, own]
    before = np.stack(aim(earlier, pv[a, own])[:3] + aim(-earlier, pv[a, foe])[:3], 2) * valid[:, None, None]
    for sign, key in ((1, "move"), (-1, "reverse")):
        step = vec + sign * 6 * (velocity[a, foe] - velocity[a, own])
        project = np.stack(aim(step, v[a, own])[:3] + aim(-step, v[a, foe])[:3], 2)
        variants[key] = join(np.concatenate([pair, before, project], 2), hist)
    mate = 5 * (own >= 5) + np.arange(5)
    support = []
    for w in mate.T:
        w = w[:, None]
        able = (w != own) & (x[a, w, 5] > 0)
        path = p[a, foe] - p[a, w]
        out = aim(path, v[a, w])[1]
        inc = aim(-path, v[a, foe])[1]
        shooting = np.exp(-lag("shot", w, 0) / 12)
        back = np.exp(-lag("pair", 10 * w + foe, 0) / 16)
        hurt = np.exp(-lag("pair", 10 * foe + w, 0) / 16)
        support.append(
            np.stack([out, inc, out * shooting, inc * shooting, back, hurt, out * inc], 2) * able[:, :, None]
        )
    variants["support"] = join(np.concatenate([pair, np.maximum.reduce(support)], 2), hist)
    kill_age = old["ages"][idx, 2]
    after = np.flatnonzero(kill_age <= 16)
    order = after[np.argsort(t[after], kind="stable")]
    code = at[:, 0] - kill_age
    first = np.zeros(len(r), bool)
    first[order[np.unique(code[order], return_index=True)[1]]] = True
    return variants, dict(r=r, t=t, u=u, ok=ok, y=y, win=win, first=first, core=core, times=np.column_stack(times))


class Net(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def layer(d, w):
            return torch.nn.Parameter(torch.randn(n, d, w, device="cuda") * (1.35 / d**0.5))

        self.enc = layer(d, 48)
        self.mid = layer(48, 32)
        self.head = layer(32, 4)
        self.pool = layer(32, 5)

    def forward(self, x):
        n, t = x.shape[:2]
        ok = x.abs().sum(-1) > 0
        h = F.silu(x.flatten(1, 2) @ self.enc)
        h = F.dropout(F.silu(h @ self.mid), 0.14, self.training)
        a = (h @ self.head).view(n, t, 5, 4).transpose(2, 3).masked_fill(~ok.unsqueeze(2), -90) - 3
        pooled = h.view(n, t, 5, 32).sum(2) / ok.sum(2, keepdim=True)
        b = pooled @ self.pool
        raw = torch.cat([a, b[..., :4, None] - 7], 3)
        return F.pad(raw, (1, 0)).log_softmax(-1), b[..., 4]


def fit(data, y, w, tr, te, named, seed):
    torch.manual_seed(seed)
    net = Net(len(tr), data["real"].shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.18, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p, q = net(data["real"][h])
        target = y[h]
        if named != "blind":
            ll = p.gather(-1, target[..., None]).squeeze(-1)
        else:
            ll = torch.where(target == 0, p[..., 0], p[..., 1:].logsumexp(-1))
        loss = F.binary_cross_entropy_with_logits(q, w[h], reduction="sum") - ll.sum() * (named != "direct")
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        size = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(t), size) for t in te]))
        valid = tensor(np.arange(size)[None] < te.sum(1)[:, None])
        result = {}
        for key, x in data.items():
            out = []
            for h in ix.split(256, 1):
                p, q = net(x[h])
                out.append(torch.cat([p.exp().flatten(2), q.sigmoid()[..., None]], 2))
            result[key] = torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = data(d)
    data_gpu = {k: tensor(v) for k, v in x.items()}
    y = tensor(z["y"])
    w = tensor(z["win"].astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        assert not (tr & te).any()
        for tag in ("named", "blind", "move", "support", "direct"):
            features = dict(real=data_gpu[tag if tag in ("move", "support") else "real"])
            if split == "strict" and tag == "named":
                features.update({k: data_gpu[k] for k in ("wrong", "old", "mirror")})
            if split == "strict" and tag == "move":
                features["reverse"] = data_gpu["reverse"]
            results = [fit(features, y, w, tr, te, tag, seed) for seed in (461, 462)]
            for key in features:
                pred = np.mean([b[key] for b in results], axis=0)
                p = pred[:, :28].reshape(-1, 4, 7)
                np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
                z[split + "_" + (tag if key == "real" else key)] = pred
                print(
                    split,
                    tag,
                    key,
                    round(time.monotonic() - start, 1),
                    ((1 - p[:, :, 0] - (z["y"] > 0).astype(float)) ** 2).mean(0),
                    flush=True,
                )
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **z)


if __name__ == "__main__":
    main()
