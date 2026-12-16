"""Shared player history encoder with interval hazards and joint path supervision."""

import sys

import numpy as np
import pandas as pd
import torch
from swing15 import DEST, load_forecasts, partition, round_weights
from torch import nn
from torch.nn import functional as F
from transitions15 import targets

MODES = ("base", "hazard", "joint", "single", "masked", "combined", "shuffled")
SEEDS = (91015, 92015, 93015)


def build(d, h, r):
    _, idx = targets(d, h, r)
    i = np.flatnonzero(idx >= 0)
    active = h[:, -1, :, 5] > 0
    path = np.zeros((len(h), 10, 10, 3), np.float32)
    present = np.zeros((len(h), 10, 10), bool)
    fut = h[idx[i], 7:17]
    present[i] = fut[..., 5] > 0
    path[i] = ((fut[..., :3] - h[i, -1:, :, :3]) / 300).clip(-4, 4)
    assert not (present & ~active[:, None]).any()
    changes = (active[:, None] & ~present).reshape(len(h), 10, 2, 5).sum(-1)
    gap = np.sign(changes[:, :, 1] - changes[:, :, 0]).astype(int)
    event = (gap != 0) & (idx[:, None] >= 0)
    first = event.argmax(1)
    cause = np.where(event.any(1), gap[np.arange(len(h)), first], 0)
    event_code = np.where(event.any(1), first * 2 + (cause > 0), 20)
    event_code[idx < 0] = -1
    print(
        "linked, transient, first opposite final",
        len(i),
        ((cause[i] != 0) & (gap[i, -1] == 0)).sum(),
        (cause[i] * gap[i, -1] < 0).sum(),
        flush=True,
    )
    return idx, path, present, event_code


class Encoder(nn.Module):
    def __init__(self, width=19):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(17 * width, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 48))
        self.mix = nn.Sequential(nn.Linear(48 * 3 + 20, 64), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(256 + 20, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.2), nn.Linear(96, 3)
        )
        self.rate = nn.Linear(276, 20)
        self.modes = nn.Linear(276, 3)
        self.paths = nn.Linear(64, 3 * 10 * 3)
        self.reconstruct = nn.Linear(64, 8 * 4)

    def forward(self, c, x, live):
        z = self.enc(x.flatten(2))

        def pool(v):
            v = v.reshape(len(x), 2, 5, -1)
            mask = live.reshape(len(x), 2, 5, 1)
            return (v * mask).sum(2) / mask.sum(2).clamp_min(1)

        mean = pool(z)
        context = torch.cat([mean, mean.flip(1)], -1).repeat_interleave(5, 1)
        u = self.mix(torch.cat([z, context, c[:, None].expand(-1, 10, -1)], -1))
        peak = u.masked_fill(~live[:, :, None], -1e5).reshape(len(x), 2, 5, -1).amax(2)
        scene = torch.cat([c, pool(u).flatten(1), peak.flatten(1)], 1)
        return self.out(scene), scene, u


def hazard(logits, code):
    # Competing piecewise constant rates integrated over each half-second bin.
    rate = F.softplus(logits.reshape(-1, 10, 2) - 3).clamp_min(1e-7)
    total = rate.sum(-1, keepdim=True)
    log_surv = -0.5 * total
    onset = log_surv.cumsum(1) - log_surv
    mass = onset + (-log_surv.expm1()).log() + rate.log() - total.log()
    logp = torch.cat([mass.flatten(1), log_surv.sum(1)], 1)
    loss = F.nll_loss(logp, code, ignore_index=-1, reduction="sum") / (code >= 0).sum().clamp_min(1)
    return loss, logp


def pathloss(model, z, u, path, present, single):
    pred = model.paths(u).reshape(-1, 10, 3, 10, 3).permute(0, 2, 3, 1, 4)
    err = (pred - path[:, None]).square().sum(-1)
    n = present.sum((1, 2))
    cost = (err * present[:, None]).sum((2, 3)) / n[:, None].clamp_min(1)
    loss = cost[:, 0] if single else -torch.logsumexp(model.modes(z).log_softmax(1) - cost * 4, 1) / 4
    return loss.sum() / (n > 0).sum().clamp_min(1)


def fit(inputs, tr, te, mode, seed):
    c, x, live, y, w, path, present, code, drift = inputs
    torch.manual_seed(seed)
    model = Encoder(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03, fused=True)
    if mode in ("masked", "combined"):
        for _ in range(4):
            for b in tr[torch.randperm(len(tr), device="cuda")].split(512):
                mask = (torch.rand_like(live[b].float()) < 0.3) & live[b]
                a = x[b].clone()
                a[:, :, :-1] = a[:, :, :-1].masked_fill(mask[:, :, None, None], 0)
                a[:, :, -1, 15:19] = a[:, :, -1, 15:19].masked_fill(mask[:, :, None], 0)
                _, _, u = model(c[b], a, live[b])
                target = x[b, :, -8:, 15:19].flatten(2)
                loss = ((model.reconstruct(u) - target).square().mean(2) * mask).sum() / mask.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03, fused=True)
    torch.manual_seed(seed + 500)
    out = []
    for epoch in range(10):
        model.train()
        for b in tr[torch.randperm(len(tr), device="cuda")].split(512):
            logits, z, u = model(c[b], x[b], live[b])
            cost = (F.cross_entropy(logits, y[b], reduction="none") * w[b]).mean()
            if mode in ("hazard", "combined"):
                cost = cost + 0.15 * hazard(model.rate(z), code[b])[0]
            if mode in ("single", "joint", "shuffled", "combined"):
                target, mask = path[b], present[b]
                if drift is not None:
                    target = target - drift[b]
                if mode == "shuffled":
                    # Rotate complete future trajectories among currently active teammates.
                    active = live[b].reshape(-1, 2, 5)
                    rank = active.long().cumsum(2) - 1
                    order = (~active).long().argsort(dim=2, stable=True)
                    index = order.gather(2, (rank + 1) % active.sum(2, keepdim=True).clamp_min(1))
                    index = torch.where(active, index, torch.arange(5, device="cuda"))
                    index = (index + torch.tensor([0, 5], device="cuda")[None, :, None]).flatten(1)
                    target = target.gather(2, index[:, None, :, None].expand_as(target))
                    mask = mask.gather(2, index[:, None, :].expand_as(mask))
                cost = cost + 0.15 * pathloss(model, z, u, target, mask, mode == "single")
            opt.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        if epoch in (7, 9):
            model.eval()
            with torch.no_grad():

                def score(a):
                    return model(c[te], a, live[te])[0].softmax(1)

                original = x[te]
                predictions = [score(original)]
                if mode in ("base", "combined"):
                    for j in range(10):
                        altered = original.clone()
                        altered[:, j, :, :15] = original[:, j, -1:, :15]
                        altered[:, j, :, 15:19] = 0
                        altered[:, j, :, 19:] = original[:, j, -1:, 19:]
                        predictions.append(score(altered))
                out.append(torch.stack(predictions))
    diagnostics = {}
    with torch.no_grad():
        if mode in ("joint", "shuffled", "combined", "single"):
            _, scene, u = model(c[te], x[te], live[te])
            q = model.paths(u).reshape(-1, 10, 3, 10, 3).permute(0, 2, 3, 1, 4)
            truth = path[te]
            valid = present[te]
            count = valid.sum((1, 2))
            use = count > 0

            def error(v):
                return ((v - truth[:, None]).norm(dim=-1) * valid[:, None]).sum((2, 3)) / count[:, None].clamp_min(1)

            mode_probs = model.modes(scene).softmax(1)
            if mode == "single":
                mode_probs = torch.zeros_like(mode_probs)
                mode_probs[:, 0] = 1
                q = q[:, :1].expand_as(q)
            if drift is not None:
                q = (q + drift[te, None]).clamp(-4, 4)
            mean = (q * mode_probs[:, :, None, None, None]).sum(1, keepdim=True)
            diagnostics = dict(
                scenes=use.sum().item(),
                persistence=error(torch.zeros_like(mean))[use].mean().item(),
                mean_error=error(mean)[use].mean().item(),
                oracle_error=error(q)[use].min(1).values.mean().item(),
                spread=((q - q.roll(1, 1)).norm(dim=-1) * valid[:, None]).sum().item() / (3 * count.sum().item()),
            )
    return torch.stack(out).mean(0).cpu().numpy(), diagnostics


def main(seeds, route=False, residual=False):
    from features14 import development
    from model import tensors

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, truth, _ = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    idx, path, present, code = build(d, h, r)
    c, base, dyn, live = tensors(d, h, "cuda")
    x = torch.cat([base, dyn], -1)
    assert x.shape[1:] == (17, 10, 19)
    if route:
        x = torch.cat([x, torch.tensor(r, device="cuda", dtype=x.dtype)], -1)
    prefix = "routepaths" if route else "paths"
    drift = None
    if residual:
        prefix = "res" + prefix
        step = (h[:, -1, :, :3] - h[:, -2, :, :3]) / 300
        mult = (0.75 ** np.arange(1, 11, dtype=float)).cumsum()
        drift = torch.tensor((step[:, None] * mult[None, :, None, None]).clip(-4, 4), device="cuda", dtype=x.dtype)
    x = x.transpose(1, 2).contiguous()
    ygpu = torch.tensor(y, device="cuda", dtype=torch.long)
    extras = [torch.tensor(v, device="cuda") for v in (path, present, code)]
    folds = []
    for fold in range(8):
        train, test = partition(d, fold)
        tr = train[y[train] < 3]
        assert np.isin(idx[tr][idx[tr] >= 0], train).all()
        w = torch.zeros(len(y), device="cuda")
        weight = round_weights(d.iloc[tr])
        w[tr] = torch.tensor(weight / weight.mean(), device="cuda", dtype=torch.float32)
        folds.append(
            (
                (c[:, :20], x, live, ygpu, w, *extras, drift),
                torch.tensor(tr, device="cuda"),
                torch.tensor(test.copy(), device="cuda"),
                test,
            )
        )
    records = []
    for seed in seeds:
        for mode in MODES:
            if residual and mode in ("base", "hazard", "masked"):
                continue
            p = np.full((11 if mode in ("base", "combined") else 1, len(dev), 3), np.nan, np.float32)
            for fold, (inputs, tr, te, test) in enumerate(folds):
                p[:, test], diagnostics = fit(inputs, tr, te, mode, seed)
                if diagnostics:
                    records.append(dict(seed=seed, recipe=mode, fold=fold, **diagnostics))
            np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
            assert np.isfinite(p).all()
            np.save(DEST / f"{prefix}-{seed}-{mode}.npy", p)
            print(seed, mode, flush=True)
    if seeds == SEEDS:
        table = pd.DataFrame(records)
        assert len(table) == 96 and np.isfinite(table.select_dtypes("number")).all().all()
        table.to_csv(DEST / f"{prefix}_trajectory.csv", index=False)


if __name__ == "__main__":
    if "--both" in sys.argv:
        main(SEEDS, False, "--residual" in sys.argv)
        main(SEEDS, True, "--residual" in sys.argv)
    else:
        main([int(k) for k in sys.argv[1:] if k.isdigit()] or SEEDS, "--route" in sys.argv, "--residual" in sys.argv)
