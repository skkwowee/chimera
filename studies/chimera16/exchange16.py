"""Marginalize round forecasts over near-term roster changes predicted from 25 cross-team pairs."""

import sys

import numpy as np
import torch
from history16 import OUT, SEEDS, development, folds, history, load_forecasts, make_blocks, round_weights, windows
from social16 import peer_index
from torch import nn
from value16 import future, targets

MODES = ("person", "peer", "team", "state", "direct", "flat")


def geometry(h):
    pos = h[:, -11:, :, :3]
    alive = h[:, -11:, :, 5] > 0
    diff = pos[:, :, :5, None] - pos[:, :, None, 5:]
    dist = np.linalg.norm(diff, axis=-1) / 2000
    active = alive[:, -1, :5, None] & alive[:, -1, None, 5:]
    g = np.stack(
        [
            dist[:, -1],
            dist[:, 0] - dist[:, -1],
            dist[:, 5] - dist[:, -1],
            dist.min(1),
            np.abs(diff[:, -1, :, :, 2]) / 300,
        ],
        -1,
    )
    assert np.isfinite(g).all()
    return (g.clip(-4, 4) * active[..., None]).astype(np.float32)


class Exchange(nn.Module):
    def __init__(self, n, width, mode):
        super().__init__()
        self.mode = mode
        self.cell = nn.GRU(width, 24, batch_first=True)
        self.player = nn.Sequential(nn.Linear(33, 32), nn.SiLU(), nn.Linear(32, 16))
        self.edge = nn.Sequential(nn.Linear(37, 32), nn.SiLU(), nn.Linear(32, 16))
        self.context = nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(160, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 10))

    def forward(self, c, z, a, idx, peer, g):
        n = len(c)
        seq = a[idx.clamp_min(0)] * (idx >= 0)[:, :, None, None]
        m = self.cell(seq.transpose(1, 2).reshape(n * 10, seq.shape[1], -1))[1][0].view(n, 10, 24)
        if self.mode == "peer":
            m = m.gather(1, peer[:, :, None].expand_as(m))
        if self.mode == "team":
            m = m.reshape(n, 2, 5, 24).mean(2).repeat_interleave(5, dim=1)
        if self.mode == "state":
            m = m * 0
        if self.mode == "flat":
            g = g * 0
        v = self.player(torch.cat([z, m], 2)).reshape(n, 2, 5, 16)
        u = self.edge(torch.cat([v[:, 0, :, None].expand(-1, -1, 5, -1), v[:, 1, None].expand(-1, 5, -1, -1), g], 3))
        active = z[:, :5, None, -1] * z[:, None, 5:, -1]
        u = u * active[..., None]
        s = self.out(
            torch.cat([self.context(c), v.mean(2).flatten(1), v.amax(2).flatten(1), u.mean((1, 2)), u.amax((1, 2))], 1)
        )
        return s.reshape(n, 5, 2).flatten(1).log_softmax(1).reshape(n, 5, 2)


def main(test, maps):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    a, idx, z = history(d, h, r)
    live = z[:, :, -1] > 0
    peer = peer_index(live)
    g = geometry(h)
    links = future(windows(d, h)[0])
    nxt = links[5]
    lost = (live & ~live[nxt.clip(min=0)]).reshape(len(d), 2, 5).any(2)
    code = np.where(nxt < 0, 4, lost[:, 0].astype(int) + 2 * lost[:, 1])
    assert set(code) == set(range(5))
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks["state"][:, :16], blocks["phase"][:, :10], blocks["economy"], blocks["route"]]).astype(
        np.float32
    )
    device = "cpu" if test else "cuda"
    a, idx, z, peer, c, g, code, w = [
        torch.as_tensor(v, device=device) for v in (a, idx, z, peer, x, g, code, round_weights(d).astype(np.float32))
    ]
    scores = np.full((len(MODES), len(SEEDS), n, 6), np.nan, dtype=np.float32)
    for f, name, tr, te in folds(d, maps):
        for part in (tr, te):
            assert np.isin(nxt[part], np.r_[part, -1]).all()
            assert np.isin(idx[part.copy()].cpu().numpy(), np.r_[part, -1]).all()
        target = torch.as_tensor(targets(d, x, links, tr, te)[10], device=device)
        train = torch.tensor(tr.copy(), device=device)
        std, mean = torch.std_mean(c[train], dim=0, unbiased=False)
        norm = ((c - mean) / std.clamp_min(1e-5)).clamp(-6, 6)
        norm[:, std < 1e-5] = 0
        for j, seed in enumerate(SEEDS):
            for i, mode in enumerate(MODES):
                torch.manual_seed(seed)
                model = Exchange(c.shape[1], a.shape[2], mode).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
                for _ in range(2):
                    for b in train[torch.randperm(len(tr), device=device)].split(384):
                        lp = model(norm[b], z[b], a, idx[b], peer[b], g[b])
                        marginal = lp.logsumexp(1)
                        joint = lp[torch.arange(len(b), device=device), code[b]]
                        t = torch.stack([1 - target[b], target[b]], 1)
                        logp = marginal if mode == "direct" else 0.5 * (marginal + joint)
                        loss = -(w[b] * (logp * t).sum(1)).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                        opt.step()
                        if test:
                            model.eval()
                            order = [2, 0, 1, 4, 3, 6, 9, 7, 8, 5]
                            if mode != "peer":
                                s = model(norm[b], z[b], a, idx[b], peer[b], g[b])
                                ss = model(
                                    norm[b],
                                    z[b][:, order],
                                    a[:, order],
                                    idx[b],
                                    peer[b],
                                    g[b][:, order[:5]][:, :, [1, 4, 2, 3, 0]],
                                )
                                torch.testing.assert_close(s, ss)
                            break
                    if test:
                        break
                model.eval()
                with torch.no_grad():
                    for b in torch.tensor(te.copy(), device=device).split(384):
                        p = model(norm[b], z[b], a, idx[b], peer[b], g[b]).exp()
                        scores[i, j, b.cpu().numpy()] = torch.cat([p[:, :, 1:].sum(1), p.sum(2)], 1).cpu().numpy()
            if test:
                np.testing.assert_allclose(scores[:, j, te, 1:].sum(-1), 1, atol=1e-6)
                print("Verified marginalization, links, gradients, permutation invariance")
                return
        print(f, name, flush=True)
    assert np.isfinite(scores).all()
    split = "maps" if maps else "teams"
    for i, mode in enumerate(MODES):
        np.save(OUT / f"exchange-{split}-{mode}.npy", scores[i, :, :, 0])
    np.savez(OUT / f"roster-{split}.npz", p=scores[:, :, :, 1:].mean(1), y=code[:n].cpu().numpy())


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv)
