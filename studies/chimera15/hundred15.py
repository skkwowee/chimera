"""Ten history representations, two network designs, five team targets."""

import sys

import numpy as np
import torch
from swarm15 import features
from swing15 import DEST, load_forecasts, partition, round_weights
from torch import nn

TASKS = ("endpoint", "terminal", "winner", "change", "direction")
ARCH = ("plain", "residual")
VIEWS = ("base", "clock", "burst", "motion", "pose", "spread", "turn", "response", "coupled", "all")


def views(d, h, r, follow=False):
    from features14 import make_blocks

    base = make_blocks(d, h, r)
    core = np.column_stack([base[k] for k in ("state", "phase", "economy", "route")])
    extra = features(h)
    live = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    n = live.sum(2).clip(min=1)

    def pool(v):
        z = v.reshape(-1, 2, 5)
        return np.column_stack(
            [(z * live).sum(2) / n, np.where(live, z, -np.inf).max(2), np.where(live, z, np.inf).min(2)]
        )

    xyz = h[:, -9:, :, :3].reshape(-1, 9, 2, 5, 3)
    center = (xyz * live[:, None, :, :, None]).sum(3) / n[:, None, :, None]
    radius = np.linalg.norm(xyz - center[:, :, :, None], axis=-1)
    speed = np.linalg.norm(np.diff(xyz, axis=1), axis=-1)
    turn = np.abs((np.diff(h[:, -9:, :, 3], axis=1) + 180) % 360 - 180).reshape(speed.shape)
    posture = np.any(np.diff(h[:, -9:, :, 10:13], axis=1) != 0, axis=-1).reshape(speed.shape)
    hp = (np.diff(h[:, -9:, :, 5], axis=1) < 0).reshape(speed.shape)
    response = []
    for i in (1, 2, 4):
        other = hp[:, :-i].sum(3, keepdims=True) - hp[:, :-i]
        response.append(pool(((other > 0) * posture[:, i:]).sum(1)))
    response.append(pool(hp.sum(1)))
    gap = r[:, -1, :, 2].reshape(-1, 2, 5)
    activity = speed[:, -4:].mean(1)
    groups = dict(
        clock=extra["clock"],
        burst=extra["burst"],
        motion=base["motion"],
        pose=base["pose"],
        spread=np.column_stack([pool(radius[:, -1]), pool(radius[:, -1] - radius[:, -5]), pool(radius.std(1))]),
        turn=np.column_stack(
            [pool(turn.mean(1)), pool(turn.max(1)), pool((turn * speed).mean(1)), pool(posture.sum(1))]
        ),
        response=np.column_stack(response),
        coupled=np.column_stack(
            [
                pool(np.exp(-gap) * activity),
                pool(activity * h[:, -1, :, 5].reshape(-1, 2, 5)),
                pool(activity * radius[:, -1]),
                pool(turn[:, -1] * np.exp(-gap)),
            ]
        ),
    )
    if follow:
        shifted = np.roll(hp, 3, axis=1)
        placebo = []
        for i in (1, 2, 4):
            other = shifted[:, :-i].sum(3, keepdims=True) - shifted[:, :-i]
            placebo.append(pool(((other > 0) * posture[:, i:]).sum(1)))
        groups["shift"] = np.column_stack([*placebo, response[-1]])
        groups["health"] = np.column_stack([np.zeros_like(groups["response"][:, :-6]), response[-1]])
        groups["patch"] = np.column_stack(
            [pool(v[:, i : i + 2].mean(1)) for v in (speed, turn, posture, hp) for i in (0, 2, 4, 6)]
        )
        groups["phasepatch"] = np.column_stack(
            [groups["patch"], groups["patch"] * (d.seconds.to_numpy()[:, None] >= 60)]
        )
    for key in ("base", "response", "shift", "health", "patch", "phasepatch") if follow else VIEWS:
        more = [] if key == "base" else list(groups.values()) if key == "all" else [groups[key]]
        a = np.column_stack([core, *more]).astype(np.float32)
        assert np.isfinite(a).all()
        yield key, a


class Net(nn.Module):
    def __init__(self, width, size, res):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.SiLU())
        self.hidden = nn.Sequential(nn.Dropout(0.2), nn.Linear(96, 96), nn.LayerNorm(96), nn.SiLU())
        self.out = nn.Linear(96, size)
        self.res = res

    def forward(self, x):
        z = self.stem(x)
        return self.out(self.hidden(z) + (z if self.res else 0))


def fit(x, y, w, tr, te, size, res, seed):
    torch.manual_seed(seed)
    model = Net(x.shape[1], size, res).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04, fused=True)
    std, mean = torch.std_mean(x[tr], dim=0)
    z = ((x - mean) / std.clamp_min(0.0001)).clamp(-5, 5)
    z[:, std < 0.0001] = 0
    weight = w / w[tr].mean()
    predictions = []
    for epoch in range(12):
        model.train()
        for b in tr[torch.randperm(len(tr), device="cuda")].split(512):
            loss = (nn.functional.cross_entropy(model(z[b]), y[b], reduction="none") * weight[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (7, 9, 11):
            model.eval()
            with torch.no_grad():
                predictions.append(model(z[te]).softmax(1))
    return torch.stack(predictions).mean(0).cpu().numpy()


def main(seed, follow=False):
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    dev, actual, _ = load_forecasts()
    np.testing.assert_array_equal(actual, y[: len(dev)])
    targets = dict(
        endpoint=y,
        terminal=(y >= 3).astype(int),
        winner=np.where(y >= 3, y - 3, -1),
        change=np.where(y < 3, y != 1, -1),
        direction=np.where(np.isin(y, [0, 2]), y == 2, -1),
    )
    folds = [partition(d, i) for i in range(8)]
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(dev)))
    prepared = {}
    for task, label in targets.items():
        parts = []
        for train, test in folds:
            tr = train[label[train] >= 0]
            w = torch.zeros(len(y), device="cuda")
            w[tr] = torch.as_tensor(round_weights(d.iloc[tr]), device="cuda", dtype=torch.float32)
            parts.append((w, torch.tensor(tr.copy(), device="cuda"), torch.tensor(test.copy(), device="cuda"), test))
        prepared[task] = (torch.as_tensor(label, device="cuda", dtype=torch.long), parts)
    for key, a in views(d, h, r, follow):
        x = torch.as_tensor(a, device="cuda")
        for arch in ("residual",) if follow else ARCH:
            for task, (label, parts) in prepared.items():
                if follow and task != "direction":
                    continue
                size = 5 if task == "endpoint" else 2
                pred = np.full((len(dev), size), np.nan, np.float32)
                for fold, (w, tr, te, test) in enumerate(parts):
                    pred[test] = fit(x, label, w, tr, te, size, arch == "residual", seed + fold)
                assert np.isfinite(pred).all()
                np.testing.assert_allclose(pred.sum(1), 1, atol=1e-6)
                np.save(DEST / f"hundred-{seed}-{key}-{arch}-{task}.npy", pred)
            print(seed, key, arch, flush=True)


if __name__ == "__main__":
    for seed in sys.argv[1:]:
        if seed != "--follow":
            main(int(seed), "--follow" in sys.argv)
