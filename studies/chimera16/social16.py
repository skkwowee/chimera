"""Jointly forecast round result and next-window player behavior using shared social context."""

import sys

import numpy as np
import torch
from history16 import (
    OUT,
    SEEDS,
    Model,
    development,
    folds,
    history,
    load_forecasts,
    make_blocks,
    round_weights,
    windows,
)
from torch import nn
from value16 import future, targets

MODES = ("person", "peer", "team", "state", "winner", "scramble")


def peer_index(live):
    # For each active slot, find the next active teammate cyclically.
    ids = np.broadcast_to(np.arange(10), live.shape)
    pick = ids.copy()
    for shift in range(4, 0, -1):
        candidate = (ids // 5) * 5 + (ids + shift) % 5
        pick = np.where(live & np.take_along_axis(live, candidate, axis=1), candidate, pick)
    np.testing.assert_array_equal(np.sort(pick, axis=1), ids)
    assert ((pick // 5) == (ids // 5)).all()
    return pick


class Social(Model):
    def __init__(self, n, width, mode):
        super().__init__(n, width, mode)
        self.interact = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 24))
        self.aux = nn.Linear(24, 4)

    def forward(self, c, z, a, idx, peer):
        n = len(c)
        seq = a[idx.clamp_min(0)] * (idx >= 0)[:, :, None, None]
        b = seq.transpose(1, 2).reshape(n * 10, seq.shape[1], -1)
        mem = self.history(b)[1][0].reshape(n, 10, 24)
        if self.mode == "peer":
            mem = mem.gather(1, peer[:, :, None].expand_as(mem))
        if self.mode == "team":
            mem = mem.reshape(n, 2, 5, 24).mean(2).repeat_interleave(5, dim=1)
        if self.mode == "state":
            mem = mem * 0
        v = self.person(torch.cat([z, mem], 2)).reshape(n, 2, 5, 24)
        pool = v.mean(2, keepdim=True)
        u = v + self.interact(torch.cat([v, pool.expand_as(v), pool.flip(1).expand_as(v)], 3))
        s = self.out(torch.cat([self.context(c), u.mean(2).flatten(1), u.amax(2).flatten(1)], 1)).flatten()
        return s, self.aux(u.flatten(1, 2))


def main(test, maps, audit=False, variant=None):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    a, idx, z = history(d, h, r)
    live = z[:, :, -1] > 0
    peer = peer_index(live)
    links = future(windows(d, h)[0])
    nxt = links[5]
    valid = live & (nxt[:, None] >= 0)
    # Conditional on having another window. The indicator never enters the scorer.
    later = a[nxt.clip(min=0)]
    label = np.stack(
        [later[:, :, 1] > 0.45, later[:, :, 3] > 0.25, later[:, :, 4] > 0, h[nxt.clip(min=0), -1, :, 5] <= 0], 2
    ).astype(np.float32)
    factory, profile, events = Social, "social", "behavior"
    if variant:
        assert not audit or variant.PROFILE in ("additive", "habit", "support")
        factory, profile, events = variant.Network, variant.PROFILE, variant.PROFILE + "events"
        a = variant.pack_rounds(d, h, r) if hasattr(variant, "pack_rounds") else variant.pack(h, r)
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks["state"][:, :16], blocks["phase"][:, :10], blocks["economy"], blocks["route"]]).astype(
        np.float32
    )
    device = "cpu" if test else "cuda"
    a, idx, z, peer, c, label, valid, w = [
        torch.as_tensor(v, device=device)
        for v in (a, idx, z, peer, x, label, valid, round_weights(d).astype(np.float32))
    ]
    seeds = (*SEEDS, 1611, 1612, 1613) if audit else SEEDS
    modes = ("person", "peer", "reverse") if audit else MODES
    if variant:
        modes = ("person",) if audit else variant.MODES
    scores = np.full((len(modes), len(seeds), n, 41), np.nan, dtype=np.float32)
    if audit:
        if profile == "additive":
            decomposition = np.full((len(seeds), n, 21), np.nan, dtype=np.float32)
        inverse = peer.argsort(1)
        own = torch.arange(10, device=device).expand_as(peer)
        assert torch.equal(peer.gather(1, inverse), own)
        probes = [peer, inverse, torch.where(own < 5, peer, own), torch.where(own >= 5, peer, own)]
        if profile == "habit":
            probes.extend([own, own, own])
        if profile == "support":
            probes = [own] * 32
        sensitivity = np.full((len(probes), len(seeds), n), np.nan, dtype=np.float32)
    for f, name, tr, te in folds(d, maps):
        for part in (tr, te):
            assert np.isin(nxt[part], np.r_[part, -1]).all()
            assert np.isin(idx[part.copy()].cpu().numpy(), np.r_[part, -1]).all()
        target = torch.as_tensor(targets(d, x, links, tr, te)[10], device=device)
        train = torch.tensor(tr.copy(), device=device)
        std, mean = torch.std_mean(c[train], dim=0, unbiased=False)
        norm = ((c - mean) / std.clamp_min(1e-5)).clamp(-6, 6)
        norm[:, std < 1e-5] = 0
        for j, seed in enumerate(seeds):
            for i, mode in enumerate(modes):
                torch.manual_seed(seed)
                assignment = inverse if mode == "reverse" else peer
                model = factory(c.shape[1], a.shape[2], "peer" if mode == "reverse" else mode).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
                for _ in range(2):
                    for b in train[torch.randperm(len(tr), device=device)].split(384):
                        s, p = model(norm[b], z[b], a, idx[b], assignment[b])
                        y = label[b]
                        if mode == "scramble":
                            y = y.gather(1, peer[b, :, None].expand_as(y))
                        aux = nn.functional.binary_cross_entropy_with_logits(p, y, reduction="none").mean(2)
                        aux = (aux * valid[b]).sum(1) / valid[b].sum(1).clamp_min(1)
                        if variant and hasattr(variant, "penalty"):
                            aux = aux + variant.penalty(mode, p, y, valid[b])
                        win = nn.functional.binary_cross_entropy_with_logits(s, target[b], reduction="none")
                        loss = (w[b] * (win + (0 if mode == "winner" else 1.5) * aux)).mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                        opt.step()
                        if test:
                            model.eval()
                            order = [2, 0, 1, 4, 3, 6, 9, 7, 8, 5]
                            if mode not in ("peer", "reverse"):
                                s, p = model(norm[b], z[b], a, idx[b], assignment[b])
                                ss, pp = model(norm[b], z[b][:, order], a[:, order], idx[b], assignment[b])
                                torch.testing.assert_close(s, ss)
                                torch.testing.assert_close(p[:, order], pp)
                            break
                    if test:
                        break
                model.eval()
                with torch.no_grad():
                    for b in torch.tensor(te.copy(), device=device).split(384):
                        s, p = model(norm[b], z[b], a, idx[b], assignment[b])
                        if audit and mode == "person":
                            if profile == "additive":
                                parts = model.decomposition
                                for start in (1, 11):
                                    torch.testing.assert_close(
                                        parts[:, 0] + parts[:, start : start + 10].sum(1), s, atol=1e-5, rtol=1e-5
                                    )
                                decomposition[j, b.cpu().numpy()] = parts.cpu().numpy()
                            model.mode = "peer"
                            for k, perm in enumerate(probes):
                                if profile == "support":
                                    model.mode = k
                                if profile == "habit" and k >= 4:
                                    model.mode = ("current", "uniform", "team")[k - 4]
                                alt, _ = model(norm[b], z[b], a, idx[b], perm[b])
                                sensitivity[k, j, b.cpu().numpy()] = alt.sigmoid().cpu().numpy()
                            if test:
                                model.mode = 0 if profile == "support" else "peer"
                                same, _ = model(norm[b], z[b], a, idx[b], own[b])
                                torch.testing.assert_close(s, same)
                            model.mode = mode
                        scores[i, j, b.cpu().numpy()] = torch.cat([s[:, None], p.flatten(1)], 1).sigmoid().cpu().numpy()
            if test:
                assert np.isfinite(scores[:, j, te]).all()
                print("Verified forward, gradient, permutation, and linked targets")
                return
        print(f, name, flush=True)
    assert np.isfinite(scores).all()
    split = "maps" if maps else "teams"
    if audit:
        assert np.isfinite(sensitivity).all()
        if profile == "support":
            np.savez(OUT / f"content-{split}.npz", winner=scores[0, :, :, 0], probe=sensitivity)
            return
        if profile == "habit":
            np.savez(OUT / f"habitcheck-{split}.npz", winner=scores[0, :, :, 0], probe=sensitivity)
            return
        if profile == "additive":
            assert np.isfinite(decomposition).all()
            np.savez(OUT / f"terms-{split}.npz", winner=scores[0, :, :, 0], probe=sensitivity, parts=decomposition)
            return
        np.savez(OUT / f"audit-{split}.npz", winner=scores[:, :, :, 0], probe=sensitivity)
        return
    for i, mode in enumerate(modes):
        np.save(OUT / f"{profile}-{split}-{mode}.npy", scores[i, :, :, 0])
    np.save(OUT / f"{events}-{split}.npy", scores[:, :, :, 1:].mean(1).reshape(len(modes), n, 10, 4))
    np.savez(
        OUT / f"{events}-local.npz",
        label=label[:n].cpu().numpy(),
        valid=valid[:n].cpu().numpy(),
        peer=peer[:n].cpu().numpy(),
    )


if __name__ == "__main__":
    main("--test" in sys.argv, "--maps" in sys.argv, "--audit" in sys.argv)
