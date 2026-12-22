"""Wollastonite. First gun kill, then which teammate trades?

Consider every development miss, even when the next second is quiet.
Forecast the first opposing firearm kill through tick 64. Break ties
by victim slot. The reply is an opposing gun kill of that killer by
the victim's teammate strictly later and within 96 ticks of the first
kill. Preserve round endings and never use the actual kill time in
forecasting. Source and timing are training targets only. All analysis
is spectator-only. Early covers ticks 1..32 and late 33..96.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import BATCH, ROOT, STEPS, F, development, g, m, prepare, tensor, torch

FILE = ROOT / "wollastonitetrade-pairs-local.npz"


def labels(z):
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, i, j, gun, kind, _ = f["events"].T
    h = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (kind == 1) & (gun == 1)
    r, t, i, j = (a[h] for a in (r, t, i, j))
    key = r.astype(np.int64) * 10**7 + t
    order = np.lexsort((j, key))
    u = z["u"]
    now = z["r"] * 10**7 + z["t"]
    idx = np.searchsorted(key[order], now, side="right")
    ix = order[idx.clip(max=len(order) - 1)]
    lag = key[ix] - now
    valid = (idx < len(order)) & (lag <= 64)
    victim = j[ix]
    killer = i[ix]
    at = (r.astype(np.int64) * 100 + j) * 10**7 + t
    sort = at.argsort()
    ask = (z["r"] * 100 + killer) * 10**7 + z["t"] + lag
    pos = np.searchsorted(at[sort], ask, side="right")
    nxt = sort[pos.clip(max=len(order) - 1)]
    delay = at[nxt] - ask
    helper = i[nxt]
    response = valid & (pos < len(order)) & (delay <= 96)
    row = np.arange(len(u))
    assert z["live"][row[valid], victim[valid]].all()
    assert z["live"][row[valid], killer[valid]].all()
    assert z["live"][row[response], helper[response]].all()
    assert ((helper[response] != victim[response]) & (helper[response] // 5 == victim[response] // 5)).all()
    first = np.where(valid, 1 + victim * 5 + killer % 5, 0)
    reply = np.where(response, 1 + helper % 5 + 5 * (delay > 32), 0)
    return dict(first=first, reply=reply, lag=np.where(valid, lag, 999), delay=np.where(response, delay, 999))


class Trade(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 12)
        self.slot = tensor(np.arange(5))

    def forward(self, x, obs=None):
        n, t = x.shape[:2]
        live = x[..., 0] > 0
        h = F.silu(x.flatten(1, 2) @ self.enc)
        raw = (F.dropout(F.silu(h @ self.mix), 0.12, self.training) @ self.head).view(n, t, 5, 5, 12)
        edges = torch.cat([raw[..., :6], raw[..., 6:].transpose(2, 3)], 2)
        ok = live.view(n, t, 5, 5)
        ok = torch.cat([ok, ok.transpose(2, 3)], 2)
        top = F.pad((edges[..., 0] - 4).masked_fill(~ok, -90).flatten(2), (1, 0)).log_softmax(-1)
        helpers = edges[..., 1:3].view(n, t, 2, 5, 5, 2).transpose(3, 4).reshape(n, t, 10, 5, 2)
        eligible = ok.view(n, t, 2, 5, 5).transpose(3, 4).reshape(n, t, 10, 5)
        if obs is None:
            ids = tensor(np.arange(50)).view(1, 1, 50).expand(n, t, 50)
        else:
            ids = (obs - 1).clamp_min(0).unsqueeze(2)
        pick = ids // 25 * 5 + ids % 5
        vals = helpers.gather(2, pick[..., None, None].expand(-1, -1, -1, 5, 2))
        mask = eligible.gather(2, pick[..., None].expand(-1, -1, -1, 5)) & (self.slot != ((ids // 5) % 5)[..., None])
        context = edges.flatten(2, 3).gather(2, ids[..., None].expand(-1, -1, -1, 6))
        if self.mode == "blind":
            vals = vals * 0
        if self.mode == "independent":
            context = context * 0
        score = (vals + context[..., None, 3:5] - 4).masked_fill(~mask[..., None], -90)
        p = F.pad(score.transpose(3, 4).flatten(3), (1, 0)).log_softmax(-1)
        return top, p


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Trade(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = y[ix]
        f, q = net(x[ix], v[..., 0])
        top = f.gather(-1, v[..., :1]).squeeze(-1)
        next_ = q.squeeze(2).gather(-1, v[..., 1:]).squeeze(-1)
        loss = -(top + next_ * (v[..., 0] > 0)).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for h in ix.split(32, 1):
            f, q = net(x[h])
            first = f.exp()
            mass = q.exp() * first[..., 1:, None]
            by = mass[..., 1:].view(*h.shape, 10, 5, 2, 5).sum(3)
            named = by.view(*h.shape, 2, 5, 2, 5).sum((3, 4)).flatten(2)
            obs = (y[h][..., 0] - 1).clamp_min(0)
            cond = q.gather(2, obs[..., None, None].expand(-1, -1, 1, 11)).squeeze(2).exp()
            out.append(torch.cat([first, named, by.sum((2, 4)), cond], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    save = labels(z)
    save.update({k: z[k] for k in ("r", "t", "u")})
    y = tensor(np.c_[save["first"], save["reply"]].astype(np.int64))
    print("positive", (y > 0).sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("paired", "blind", "independent", "current"):
            if split != "strict" and name == "independent":
                continue
            p = np.mean(
                [
                    fit(inputs["current" if name == "current" else "stride"], y, tr, te, seed, name)
                    for seed in (761, 762)
                ],
                0,
            )
            np.testing.assert_allclose(p[:, :51].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(p[:, 51:61].sum(1), p[:, 61:63].sum(1), atol=2e-6)
            assert (p[:, 51:61].sum(1) + p[:, 0] <= 1.00001).all()
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, 51:61].sum(1) - (save["reply"] > 0).astype(float)) ** 2).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
