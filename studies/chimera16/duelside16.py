"""Which team loses a player first? Symmetric pairing, antisymmetric direction."""

import sys

import numpy as np
import torch
from fallpair16 import labels
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from order16 import sequence
from social16 import peer_index
from torch import nn


def features(h):
    x = h[:, -1]
    live = x[..., 5] > 0
    idx = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (idx[:, None] // 5 != idx // 5)
    dist, aim = angles(x)
    _, prior = angles(h[:, -2])
    data = np.load(OUT / "pastview-local.npz")
    seen = data["possible"] & valid[:, None]
    gun = np.load(OUT / "fireclock-local.npz")["counts"]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    speed = np.linalg.norm(x[..., :2] - h[:, -2, :, :2], axis=-1) / 125
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0].any(1)
    team = live.reshape(len(x), 2, 5).sum(2)[:, idx // 5]
    near = np.exp(-dist / 900)
    now = seen[:, -1]
    player = np.stack(
        [x[..., 5] / 100, x[..., 6] / 100, x[..., 7] / 5000, team / 5, idx[None, :] // 5 + 0 * speed, x[..., 13]], -1
    )
    act = np.stack([ready, gun[:, -1] > 0, gun[:, :-1].sum(1) / 10, speed, step, data["flash"][:, -1] > 0], -1)
    target = near * aim * valid
    direct = np.stack([near, aim, prior, now, seen[:, -2], seen[:, -5:].any(1), target, data["smoke"][:, -1]], -1)

    def pairs(z):
        return np.stack([z[:, :5, 5:], z[:, 5:, :5].swapaxes(1, 2)], 1).reshape(len(x), 2, 25, -1).astype("f")

    def expand(z):
        return pairs(np.broadcast_to(z[:, :, None, :], (*valid.shape, z.shape[-1])))

    def interactions(a):
        pressure = target * a[:, :, 0, None]
        cover = pressure.sum(1)[:, None, :] - pressure
        incoming = pressure.sum(1)[:, :, None] - pressure.swapaxes(1, 2)
        extra = np.stack(
            [
                cover,
                incoming,
                now * a[:, :, 0, None],
                target * a[:, :, 0, None],
                now * a[:, :, 1, None],
                now * a[:, :, 3, None],
            ],
            -1,
        )
        return np.concatenate([expand(a), pairs(extra)], -1)

    base = np.concatenate([expand(player), pairs(direct)], -1)
    shuffled = np.take_along_axis(act, peer_index(live)[..., None], 1)
    return pairs(valid)[..., 0] > 0, base, interactions(act), interactions(shuffled)


class Contest(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * width, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, z, mask):
        a = self.net(torch.cat([z, z.flip(1)], -1))
        event = a[..., 0].mean(1).masked_fill(~mask, -100)
        direction = a[:, 0, :, 1] - a[:, 1, :, 1]
        # First block is T killing CT, second block the reverse.
        logp = torch.stack([direction, -direction], 1).log_softmax(1) + event.log_softmax(1)[:, None]
        return logp


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    mask, base, own, peer = features(h)
    np.testing.assert_array_equal(mask[:, 0], mask[:, 1])
    ok = mask[:, 0].any(1)
    valid = mask.reshape(len(h), 2, 5, 5).copy()
    valid[:, 1] = valid[:, 1].transpose(0, 2, 1).copy()
    raw = labels(valid.reshape(len(h), 50)).reshape(len(h), 2, 5, 5)
    raw[:, 1] = raw[:, 1].transpose(0, 2, 1).copy()
    target = raw.reshape(len(h), 2, 25)
    seq = sequence()
    resolved = (seq >= 1) & (seq <= 6) & ok
    side = np.isin(seq, [1, 3, 4]).astype(int)
    np.testing.assert_array_equal(side[target.any((1, 2))], target.any(2).argmax(1)[target.any((1, 2))])
    m = torch.as_tensor(mask[:, 0], device="cuda")
    y = torch.as_tensor(target, device="cuda", dtype=torch.float32)
    s = torch.as_tensor(side, device="cuda")
    variants = [
        ("geometry", base, None, 0.4),
        ("own", base, own, 0.4),
        ("peer", base, peer, 0.4),
        ("direction", base, own, 0),
    ]
    profile = "duelside"
    audit = "--audit" in sys.argv
    if "--health" in sys.argv or audit:
        profile = "duelhealth"
        live = h[:, -1, :, 5] > 0
        hp = h[:, -1, :, 5] / 100
        shifted = np.take_along_axis(hp, peer_index(live), 1)
        mean = hp.reshape(len(h), 2, 5).sum(2) / live.reshape(len(h), 2, 5).sum(2).clip(min=1)
        uniform = np.repeat(mean, 5, axis=1)
        variants = []
        for name, z in [("shifthp", shifted), ("meanhp", uniform), ("nohp", hp * 0)]:
            copy = base.copy()
            a, b = np.indices((5, 5)).reshape(2, 25)
            copy[:, 0, :, 0] = z[:, a]
            copy[:, 1, :, 0] = z[:, 5 + b]
            variants.append((name, copy, own, 0.4))
    if audit:
        profile = "duelaudit"
        meanbase = variants[1][1]
        variants = [("own", base, own, 0.4), ("mean", meanbase, own, 0.4)]
        groups = np.stack([a, 5 + b])
        rotations = []
        for perm in [peer_index(live), np.argsort(peer_index(live), axis=1)]:
            swap = np.take_along_axis(hp, perm, 1)
            np.testing.assert_array_equal(np.sort(swap.reshape(-1, 5)), np.sort(hp.reshape(-1, 5)))
            rotations.append(torch.as_tensor(swap[:, groups], device="cuda", dtype=torch.float32))
    if "--react" in sys.argv:
        from duelreact16 import variants_for

        assert not audit
        profile = "duelreact"
        variants = variants_for(h, base, own)
    if "--injury" in sys.argv:
        from duelreact16 import injury_variants

        assert not audit
        profile = "duelinjury"
        variants = injury_variants(h, base, own)
    for split in ("teams", "maps"):
        predictions = {}
        for name, core, extra, aux in variants:
            z = torch.as_tensor(core if extra is None else np.concatenate([core, extra], -1), device="cuda")
            p = np.full((n, 2, 25), np.nan)
            if audit and name == "own":
                masked = np.full((n, 13), np.nan)
            for fold, _, tr, te in folds(d, split == "maps"):
                tr = tr[resolved[tr]]
                te = te.copy()
                assert not np.intersect1d(tr, te).size
                train = z[tr]
                label = y[tr]
                mm = m[tr]
                side_y = s[tr]
                result = []
                altered = []
                for seed in (201, 211, 221, 231) if audit else (161, 162):
                    torch.manual_seed(seed + fold)
                    model = Contest(z.shape[-1]).cuda()
                    opt = torch.optim.AdamW(model.parameters(), lr=0.014, weight_decay=0.04)
                    for _ in range(38):
                        opt.zero_grad()
                        q = model(train, mm)
                        loss = nn.functional.nll_loss(q.logsumexp(2), side_y) - aux * (q * label).sum((1, 2)).mean()
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        q = model(z[te], m[te]).exp()
                        np.testing.assert_allclose(q.sum((1, 2)).cpu(), 1, atol=1e-5)
                        result.append(q.cpu().numpy())
                        if audit and name == "own":
                            test = z[te].clone()
                            mean_hp = torch.as_tensor(meanbase[te, :, :, 0], device="cuda")
                            changes = []
                            for j in range(11):
                                test[..., 0] = torch.where(
                                    torch.as_tensor((groups == j) | (j == 10), device="cuda"), mean_hp, z[te, ..., 0]
                                )
                                changes.append(model(test, m[te]).exp()[:, 0].sum(1))
                            for swap in rotations:
                                test[..., 0] = swap[te]
                                changes.append(model(test, m[te]).exp()[:, 0].sum(1))
                            altered.append(torch.stack(changes, 1).cpu().numpy())
                if altered:
                    masked[te] = np.mean(altered, 0)
                p[te] = np.mean(result, axis=0)
            assert np.isfinite(p).all()
            p[~ok[:n]] = 0
            predictions[name] = p
            if audit and name == "own":
                assert np.isfinite(masked).all()
                predictions["masked"] = masked
            print(split, name, flush=True)
        np.savez(OUT / f"{profile}-{split}-local.npz", **predictions)


if __name__ == "__main__":
    main()
