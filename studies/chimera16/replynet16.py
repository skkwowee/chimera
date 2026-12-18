"""Train an exchangeable duel encoder with competing damage and elimination objectives."""

import numpy as np
import pandas as pd
import torch
from firstrike16 import I, J, labels
from history16 import OUT, development, folds, load_forecasts, make_blocks, round_weights
from order16 import interval, score, weights
from projecthit16 import recipes
from replyedge16 import labels as kill
from social16 import peer_index
from torch import nn
from torch.nn import functional as F


def inputs(h):
    valid, models = recipes(h)
    base = models["speed"]
    del models
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1]
    cues = []
    for t in range(4):
        e = step[:, t, J]
        pos = h[:, t - 4, I, :3]
        location = pos + (h[:, t - 5, I, :3] - pos) * e[..., 1:2] / 32
        gap = np.linalg.norm(location - e[..., 3:], axis=2)
        cues.append((e[..., 0] > 0) & (e[..., 2] > 0) & (gap <= e[..., 2]))
    damage = (h[:, -3, :, 5] - h[:, -1, :, 5]).clip(0, 100) / 100
    z = np.dstack([base, *cues, damage[:, I], damage[:, J]])
    assert np.isfinite(z).all()
    live = h[:, -1, :, 5] > 0
    y = np.stack([labels(valid, 64), kill(live)[0]], 1)
    alt = y.copy()
    ids = 5 * I + peer_index(live)[:, J] % 5
    alt[:, :, :50] = np.take_along_axis(y[:, :, :50], ids[:, None, :], axis=2)
    np.testing.assert_allclose(alt.sum(2), 1, atol=1e-6)
    assert not (alt[:, :, :50] * ~valid[:, None, :]).any()
    return valid, z, y, alt


class Duel(nn.Module):
    def __init__(self, n, m):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(n, 32), nn.SiLU(), nn.Linear(32, 12), nn.SiLU())
        self.aux = nn.Linear(12, 2)
        nn.init.constant_(self.aux.bias, -4)
        self.value = nn.Sequential(nn.Linear(m + 48, 48), nn.SiLU(), nn.Dropout(0.25), nn.Linear(48, 1))

    def forward(self, z, mask, state):
        x = self.edge(z)
        logits = F.pad(self.aux(x).transpose(1, 2).masked_fill(~mask[:, None, :], -100), (0, 1))
        v = (x * mask[..., None]).reshape(len(z), 2, 25, 12)
        context = torch.cat([state, v.mean(2).flatten(1), v.amax(2).flatten(1)], 1)
        return self.value(context).flatten(), logits


def fit(z, mask, c, w, y, target, tr, te, mode, seed):
    torch.manual_seed(seed)
    mu = c[tr].mean(0)
    state = ((c - mu) / c[tr].std(0).clamp_min(0.01)).clamp(-5, 5)
    model = Duel(z.size(2), c.size(1)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, fused=True)
    for _ in range(150):
        ix = tr[torch.randint(len(tr), (384,), device="cuda")]
        p, q = model(z[ix], mask[ix], state[ix])
        loss = (F.binary_cross_entropy_with_logits(p, y[ix], reduction="none") * w[ix]).mean()
        if mode in ("joint", "peer"):
            loss = loss - 0.25 * (target[ix] * q.log_softmax(2)).sum(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        p, q = model(z[te], mask[te], state[te])
        return p.sigmoid().cpu().numpy(), q.softmax(2).cpu().numpy()


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    b = make_blocks(d, h, r)
    c = np.column_stack([b[k] for k in ("state", "phase", "economy", "route")]).astype("f")
    assert c.shape[1] == 95
    c[:, [16, 17, *range(20, 28), 38]] = 0
    mask, z, actual, peer = inputs(h)
    y = d.win.to_numpy(dtype="f")
    np.testing.assert_array_equal(y[:n], dev.win)
    w = round_weights(d)
    args = [torch.as_tensor(a, device="cuda", dtype=torch.float32) for a in (z, c, w / w.mean(), y, actual, peer)]
    x, state, rw, win, truth, alt = args
    valid = torch.as_tensor(mask, device="cuda")
    print(x.shape, flush=True)
    rows = []
    for split in ("teams", "maps"):
        modes = ("joint", "peer", "winner", "state")
        p = {k: np.full(n, np.nan) for k in modes}
        a = {k: np.full((n, 2, 51), np.nan) for k in modes}
        for f, name, tr, te in folds(d, split == "maps"):
            assert not np.intersect1d(tr, te).size
            train = torch.as_tensor(tr.copy(), device="cuda")
            test = torch.as_tensor(te.copy(), device="cuda")
            for k in modes:
                out = [
                    fit(
                        x,
                        valid if k != "state" else torch.zeros_like(valid),
                        state,
                        rw,
                        win,
                        alt if k == "peer" else truth,
                        train,
                        test,
                        k,
                        s,
                    )
                    for s in (178, 221)
                ]
                p[k][te], a[k][te] = [np.mean(v, axis=0) for v in zip(*out, strict=True)]
            print(split, f, name, flush=True)
        weight = weights(dev)
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        np.savez(OUT / f"replynet-{split}-local.npz", **p)
        for k in modes:
            assert np.isfinite(p[k]).all()
            aux = weight @ ((a[k] - actual[:n]) ** 2).sum(2)
            for mix in (1, 0.2):
                prob = ref + mix * (p[k] - ref)
                error = (prob - y[:n]) ** 2
                rows.append(
                    dict(
                        split=split,
                        mode=k,
                        mix=mix,
                        brier=weight @ error,
                        ece=score(prob, y[:n], weight)["ece"],
                        damage=aux[0] if k in modes[:2] else None,
                        kill=aux[1] if k in modes[:2] else None,
                        reference=weight @ (ref - y[:n]) ** 2,
                        **interval(dev, weight, (ref - y[:n]) ** 2 - error),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "replynet.csv", index=False)


if __name__ == "__main__":
    main()
