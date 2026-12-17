"""Test persistent individual replay histories against present-state and ownership controls."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera15"))
sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "chimera14"))
from features14 import development, make_blocks
from revision15 import windows
from swing15 import DEST, load_forecasts, partition, round_weights

OUT = Path("outputs/chimera16")
OUT.mkdir(parents=True, exist_ok=True)
MODES = ("person", "team", "rotate", "recent", "state")
SEEDS = (1601, 1602, 1603)


def history(d, h, r):
    prev, _ = windows(d, h)
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -10:]
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -10:]
    hp = h[:, -11:, :, 5]
    live = hp[:, :-1] > 0
    pos = h[:, -11:, :, :3]
    speed = np.linalg.norm(np.diff(pos, axis=1), axis=3) * live
    turn = abs((np.diff(h[:, -11:, :, 3], axis=1) + 180) % 360 - 180) * live
    a = np.stack(
        [
            live.mean(1),
            speed.sum(1) / 1000,
            (speed > 40).mean(1),
            turn.sum(1) / 360,
            np.maximum(0, hp[:, 0] - hp[:, -1]) / 100,
            links.sum((1, 3)),
            links.sum((1, 2)),
            *(obs[:, :, :, j].clip(0, 1).mean(1) for j in range(4)),
            *(h[:, -10:, :, j].mean(1) for j in (10, 11, 12)),
            *(r[:, -1, :, j] - r[:, 6, :, j] for j in range(4)),
        ],
        2,
    ).astype(np.float32)
    assert np.isfinite(a).all()
    # Carry one recurrent state per slot. Every row links only to preceding samples of its round.
    ix = np.arange(len(d))
    seq = []
    while (ix >= 0).any():
        seq.append(ix)
        ix = np.where(ix >= 0, prev[ix], -1)
        assert len(seq) < 80
    idx = np.stack(seq[::-1], 1)
    assert (idx[:, -1] == np.arange(len(d))).all()
    z = np.concatenate([h[:, -1, :, 5:9] / np.array([100, 100, 5000, 5000]), r[:, -1], (h[:, -1, :, 5:6] > 0)], 2)
    return a, idx, z.astype(np.float32)


class Model(nn.Module):
    def __init__(self, n, width, mode):
        super().__init__()
        self.mode = mode
        self.history = nn.GRU(width, 24, batch_first=True)
        self.person = nn.Sequential(nn.Linear(33, 48), nn.SiLU(), nn.Linear(48, 24))
        self.context = nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU())
        self.out = nn.Sequential(nn.Linear(64 + 96, 64), nn.SiLU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def forward(self, c, z, a, idx):
        n = len(c)
        # Use a fixed left-padded history so the number of steps never depends on batch composition.
        seq = a[idx.clamp_min(0)] * (idx >= 0)[:, :, None, None]
        if self.mode == "recent":
            seq[:, :-1] = 0
        b = seq.transpose(1, 2).reshape(n * 10, seq.shape[1], -1)
        memory = self.history(b)[1][0].reshape(n, 2, 5, 24)
        if self.mode == "team":
            memory = memory.mean(2, keepdim=True).expand_as(memory)
        if self.mode == "rotate":
            memory = memory.roll(1, 2)
        if self.mode == "state":
            memory = memory * 0
        v = self.person(torch.cat([z.reshape(n, 2, 5, 9), memory], 3))
        return self.out(torch.cat([self.context(c), v.mean(2).flatten(1), v.amax(2).flatten(1)], 1)).flatten()


def folds(d, maps):
    for f in range(8):
        tr, te = partition(d, f)
        for name in sorted(d.iloc[te]["map"].unique()) if maps else [None]:
            same = d["map"].eq(name).to_numpy()
            yield f, name, tr[~same[tr]], te[same[te]] if name else te


def main(test=False, maps=False, profile="history", teacher=None, modes=MODES):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    a, idx, z = history(d, h, r)
    blocks = make_blocks(d, h, r)
    c = np.column_stack([blocks[k] for k in ("state", "phase", "economy", "route")]).astype(np.float32)
    if profile in ("blind", "short") or teacher is not None:
        # Context columns 16-17 are scoreboard, 20-27 map and 38 round within half.
        assert c.shape[1] == 95
        c[:, [16, 17, *range(20, 28), 38]] = 0
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    parts = list(folds(d, maps))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, _, _, te in parts])), np.arange(n))
    for _, _, tr, te in parts:
        assert np.isin(idx[tr], np.r_[tr, -1]).all() and np.isin(idx[te], np.r_[te, -1]).all()
    device = "cpu" if test else "cuda"
    a, idx, z, c, y, w = [
        torch.as_tensor(v, device=device)
        for v in (a, idx, z, c, d.win.to_numpy(copy=True).astype(np.float32), round_weights(d).astype(np.float32))
    ]
    if test:
        print(a.shape, idx.shape, c.shape)
        order = [1, 4, 0, 2, 3, 7, 9, 5, 6, 8]
        for mode in modes:
            m = Model(c.shape[1], a.shape[2], mode).eval()
            s = m(c[:32], z[:32], a, idx[:32])
            if mode != "rotate":
                torch.testing.assert_close(s, m(c[:32], z[:32, order], a[:, order], idx[:32]))
            s.sum().backward()
            assert all(torch.isfinite(v.grad).all() for v in m.parameters())
        print("Verified links, partitions, gradients and team permutation invariance outside rotation control")
        return
    for mode in modes:
        pred = np.full((len(SEEDS), n), np.nan)
        for f, name, tr, te in parts:
            train = torch.tensor(tr.copy(), device=device)
            target = (
                y if teacher is None else torch.as_tensor(teacher(f, name, tr, te, mode), device=device, dtype=y.dtype)
            )
            std, mean = torch.std_mean(c[train], dim=0, unbiased=False)
            norm = ((c - mean) / std.clamp_min(1e-5)).clamp(-6, 6)
            norm[:, std < 1e-5] = 0
            for j, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                m = Model(c.shape[1], a.shape[2], mode).to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.03)
                for _ in range(2 if profile == "short" or teacher is not None else 4):
                    for b in train[torch.randperm(len(tr), device=device)].split(384):
                        s = m(norm[b], z[b], a, idx[b])
                        loss = nn.functional.binary_cross_entropy_with_logits(s, target[b], weight=w[b])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(m.parameters(), 1)
                        opt.step()
                m.eval()
                with torch.no_grad():
                    for b in torch.tensor(te.copy(), device=device).split(384):
                        pred[j, b.cpu().numpy()] = m(norm[b], z[b], a, idx[b]).sigmoid().cpu().numpy()
            print(mode, f, name, flush=True)
        assert np.isfinite(pred).all()
        np.save(OUT / f"{profile}-{'maps' if maps else 'teams'}-{mode}.npy", pred)


if __name__ == "__main__":
    main(
        "--test" in sys.argv,
        "--maps" in sys.argv,
        "short" if "--short" in sys.argv else "blind" if "--blind" in sys.argv else "history",
    )
