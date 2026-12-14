"""Share a player encoder between count forecasts and a separate team scoring head."""

import numpy as np
import torch
from difference15 import Difference
from normalize15 import prepare
from scene15 import Scene, loss
from swing15 import DEST, load_forecasts, partition, round_weights
from torch.nn import functional as F
from transitions15 import SEEDS, targets

MODES = ("detach", "joint", "protect", "project")


class Dual(Scene):
    def __init__(self, mode):
        super().__init__("marginal")
        self.variant = mode
        self.side = Difference(76, 55, 17, True, mode="teams")
        del self.side.history, self.side.embed, self.side.exchange

    def readout(self, c, z, valid):
        scene = super().readout(c[:, :55], z, valid)
        direction = self.side.readout(c[:, 55:], z.detach() if self.variant == "detach" else z, valid)
        return scene, direction


def combine(a, b, mode):
    dot = (a * b).sum()
    conflict = dot.clamp_max(0)
    angle = dot / (a.norm() * b.norm()).clamp_min(1e-12)
    result = a + b
    if mode in ("protect", "project"):
        result = result - a * (conflict / a.square().sum().clamp_min(1e-12))
    if mode == "project":
        result = result - b * (conflict / b.square().sum().clamp_min(1e-12))
    return result, angle


def gradients(primary, side, shared, mode):
    if mode == "detach":
        (primary + side).backward()
        return primary.new_zeros(())
    primary.backward(retain_graph=True)
    a = torch.cat([p.grad.flatten() for p in shared])
    for p in shared:
        p.grad = None
    side.backward()
    b = torch.cat([p.grad.flatten() for p in shared])
    merged, angle = combine(a, b, mode)
    for p, g in zip(shared, merged.split([p.numel() for p in shared]), strict=True):
        p.grad = g.view_as(p)
    return angle


def check():
    torch.manual_seed(15)
    a = torch.tensor([1.0, 0.0])
    for b in [torch.tensor([-1.0, 1.0]), a, -a, torch.zeros_like(a)]:
        g, _ = combine(a, b, "project")
        assert a @ g >= -1e-6 and b @ g >= -1e-6
    for mode in MODES:
        model = Dual(mode)
        x = torch.randn(8, 17, 10, 76)
        c = torch.randn(8, 110)
        valid = torch.ones(8, 10, dtype=torch.bool)
        scene, side = model(c, x, valid)
        shared = shared_params(model)
        primary = scene[0][:, 0].mean()
        other = side.square().mean()
        if mode == "joint":
            ref = torch.autograd.grad(primary + other, shared, retain_graph=True)
        gradients(primary, other, shared, mode)
        if mode == "joint":
            for p, g in zip(shared, ref, strict=True):
                torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-5)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print("Gradient combination tests passed", flush=True)


def shared_params(model):
    return [p for m in (model.embed, model.history, model.exchange) for p in m.parameters()]


def main():
    from coordinate14 import no_map
    from features14 import development

    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    d, h, r, y = development()
    dev, labels, _ = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], labels)
    a, idx = targets(d, h, r)
    original = no_map(d, h, r, "cuda")
    t = torch.tensor(y, device="cuda", dtype=torch.long)
    states = torch.tensor(a[:, :, 1], device="cuda")
    w = torch.tensor(round_weights(d), dtype=torch.float32, device="cuda")
    for mode in MODES:
        pred = np.full((len(SEEDS), len(dev), 4), np.nan)
        stats = []
        for fold in range(8):
            train, test = partition(d, fold)
            linked = idx[train]
            assert np.isin(linked[linked >= 0], train).all()
            train = train[y[train] < 3]
            changes = train[y[train] != 1]
            cw = round_weights(d.iloc[changes])
            v = torch.zeros_like(w)
            v[torch.tensor(changes, device="cuda")] = torch.tensor(
                cw / cw.mean() * len(train) / len(changes), device="cuda", dtype=w.dtype
            )
            scaled = prepare(original, changes, "all")[0]
            inputs = (torch.cat((original[0], scaled), 1), *original[1:])
            tr = torch.tensor(train, device="cuda")
            te = torch.tensor(test, device="cuda")
            for i, seed in enumerate(SEEDS):
                torch.manual_seed(seed)
                model = Dual(mode).cuda()
                shared = shared_params(model)
                opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
                angles = []
                for _ in range(12):
                    for batch in tr[torch.randperm(len(tr), device="cuda")].split(384):
                        out, side = model(*(a[batch] for a in inputs))
                        primary = (w[batch] * loss(out, t[batch], states[batch], "marginal")).mean()
                        other = F.binary_cross_entropy_with_logits(side, (t[batch] == 2).float(), weight=v[batch])
                        opt.zero_grad(set_to_none=True)
                        angles.append(gradients(primary, other, shared, mode))
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                        opt.step()
                stats.append(torch.stack(angles).cpu().numpy())
                model.eval()
                with torch.no_grad():
                    out, side = model(*(a[te] for a in inputs))
                    pred[i, test] = torch.cat([out[0], side.sigmoid()[:, None]], 1).cpu().numpy()
            print(mode, fold, flush=True)
        assert np.all((pred >= 0) & (pred <= 1))
        np.testing.assert_allclose(pred[:, :, :3].sum(2), 1, atol=1e-5)
        np.savez(DEST / f"dual-{mode}.npz", forecast=pred, angles=np.concatenate(stats))


if __name__ == "__main__":
    check()
    main()
