"""Test graph connectivity against global pair context."""

import copy
import fcntl
import os
import time
from pathlib import Path

import numpy as np
import torch
from report import blocks, events, root, rows, score
from temporal import transform
from torch import nn

out = root / "graph"
out.mkdir(exist_ok=True)
lock = (out / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def deadline():
    if time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
        raise SystemExit("cutoff")


deadline()
maps = ["de_mirage", "de_dust2", "de_inferno", "de_ancient"]
archive = rows.event.isin(events).to_numpy(copy=True)
m = torch.tensor([maps.index(q) if q in maps else 4 for q in rows["map"]])
target = torch.tensor(rows.expanded.to_numpy(), dtype=torch.float32)
p = Path("outputs/chimera08")
h = np.concatenate(
    [np.load(q) for q in [p / "archive.npy", Path("outputs/chimera07/history.npy"), p / "history.npy"]]
).astype(np.float32)
h[..., :2] /= 1000


def features(history, meta):
    # Inputs cover t-4 through t at half-second intervals.
    edge, valid, context = transform(history, meta)
    a, b = np.triu_indices(5, 1)
    xy = history[..., :2]
    active = history[:, -1, :, 2] > 0
    pair = active[:, a] & active[:, b]
    r = xy[:, :, a] - xy[:, :, b]
    dist = np.linalg.norm(r, axis=-1).transpose(0, 2, 1) * pair[..., None]
    order = np.lexsort(dist.transpose(2, 0, 1), axis=1)
    np.testing.assert_allclose(np.take_along_axis(dist, order[..., None], axis=1), edge[:, :, :9])
    velocity = np.diff(xy, axis=1) * 10
    va, vb = velocity[:, :, a], velocity[:, :, b]

    def norm(q):
        return np.linalg.norm(q, axis=-1)

    # Pair-invariant speeds and alignment. No absolute coordinates or headings.
    stats = [(norm(va) + norm(vb)) / 2, abs(norm(va) - norm(vb)), norm(va - vb), norm((va + vb) / 2)]
    extra = np.concatenate([q.transpose(0, 2, 1) for q in stats], axis=2)
    extra = np.take_along_axis(extra, order[..., None], axis=1)
    extra = np.clip(extra, 0, 3) * valid.numpy()[..., None]
    # Undo the distance sort so that indices follow the fixed incidence matrix.
    ordered = torch.cat([edge, torch.from_numpy(extra)], 2)
    undo = torch.from_numpy(np.argsort(order, axis=1))
    return ordered.gather(1, undo[:, :, None].expand(-1, -1, 49)), valid.gather(1, undo), context


meta = rows[["freeze_end", "tick", "side"]].values
x, v, c = features(h, meta)
assert x.shape == (len(rows), 10, 49) and torch.isfinite(x).all()
# Signed axis swaps and player reversal leave the pooled model unchanged.
rev = h[:256, :, [3, 1, 4, 0, 2]].copy()
rev[..., :2] = rev[..., [1, 0]]
rev[..., 0] *= -1
xr, vr, cr = features(rev, meta[:256])


a, b = np.triu_indices(5, 1)
incidence = torch.tensor((np.arange(5)[:, None] == a) | (np.arange(5)[:, None] == b), dtype=torch.float32)
left, right = incidence[a], incidence[b]
identity = torch.eye(10)
left = left - identity
right = right - identity
global_mask = torch.ones(10, 10) - identity
assert (left + right).sum(1).eq(6).all() and not (left * right).any()


class Forecaster(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(49, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(67, 32), nn.SiLU(), nn.Linear(32, 1))
        self.local = nn.ModuleList([copy.deepcopy(self.head) for _ in maps])

        self.kind = kind
        self.update = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 32))

    def forward(self, e, mask, ctx, idx):
        z = self.encoder(e)
        masked = z * mask[:, :, None]

        def mean(adj):
            return (adj @ masked) / (adj @ mask[:, :, None]).clamp_min(1)

        connected = mean(global_mask if self.kind == "global" else left + right)
        contrast = (mean(left) - mean(right)).abs() if self.kind == "endpoints" else torch.zeros_like(z)
        z = z + self.update(torch.cat([z, connected, contrast], dim=2))
        avg = (z * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        mx = z.masked_fill(~mask.bool()[:, :, None], -torch.inf).amax(1)
        f = torch.cat([avg, mx, ctx], 1)
        base = self.head(f)
        local = torch.cat([layer(f) for layer in self.local] + [base], 1)
        return torch.cat([base, local.gather(1, idx[:, None])], 1)


torch.manual_seed(17)
test_model = Forecaster("endpoints")
torch.testing.assert_close(
    test_model(x[:256], v[:256], c[:256], m[:256]), test_model(xr, vr, cr, m[:256]), atol=1e-6, rtol=1e-5
)

steps = [240, 480, 960]
kinds = ["global", "local", "endpoints"]
cols = [f"{kind}_{step}" for kind in kinds for step in steps]


def train(tr, te, kind, seed, file):
    deadline()
    assert not set(rows.event[tr]) & set(rows.event[te])
    assert not set(rows.series[tr]) & set(rows.series[te])
    mid = torch.where(torch.isin(m, torch.unique(m[tr])), m, 4)
    _, group, counts = np.unique(rows.series.values[tr], return_counts=True, return_inverse=True)
    w = 1 / counts[group]
    batches = np.random.default_rng(seed).choice(tr, (960, 192), p=w / w.sum())
    torch.manual_seed(seed)
    net = Forecaster(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    e = x
    preds = []
    for step, ids in enumerate(batches, 1):
        if step % 80 == 0:
            deadline()
        logits = net(e[ids], v[ids], c[ids], mid[ids])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target[ids, None].expand(-1, 2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in steps:
            with torch.no_grad():
                preds.append(
                    torch.cat(
                        [net(e[j], v[j], c[j], mid[j])[:, 1].sigmoid() for j in np.array_split(te, len(te) // 512 + 1)]
                    ).numpy()
                )
    if not archive[te].any():
        torch.save(net.state_dict(), file.with_suffix(".pt"))
    assert np.isfinite(preds).all()
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, p=preds, ids=te)
    os.replace(tmp, file)


for block, seeds in enumerate(blocks):
    for mode in ["event", "strict"]:
        result = rows.copy()
        folds = (
            [(e, None) for e in events + ["external"]]
            if mode == "event"
            else sorted(set(zip(rows.event[archive], rows["map"][archive])))
        )
        for i, (event, mp) in enumerate(folds):
            tr = np.flatnonzero(archive & (rows.event != event) & (rows["map"] != mp))
            te = (
                np.flatnonzero((rows.event == event) & (rows["map"] == mp))
                if mp
                else np.flatnonzero(~archive if event == "external" else rows.event == event)
            )
            if mp:
                assert not set(rows["map"][tr]) & set(rows["map"][te])
            for kind in kinds:
                pred = []
                for seed in seeds:
                    file = out / f"{mode}_{i}_{kind}_{seed}.npz"
                    if not file.exists():
                        train(tr, te, kind, seed, file)
                    with np.load(file) as z:
                        np.testing.assert_array_equal(z["ids"], te)
                        pred.append(z["p"])
                result.loc[te, [f"{kind}_{s}" for s in steps]] = np.mean(pred, axis=0).T
            print(time.strftime("%T"), block, mode, i, event, mp, flush=True)
        if mode == "strict":
            result = result[archive]
        assert result[cols].notna().all().all()
        result.to_csv(out / f"{mode}_{block}.csv.gz", index=False)
        scores = score(result, cols)
        scores.to_csv(out / f"{mode}_{block}_scores.csv")
        print(scores.loc[events].mean(), flush=True)
print("complete")
