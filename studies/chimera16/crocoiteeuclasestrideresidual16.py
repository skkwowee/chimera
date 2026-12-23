"""Predict step messages from motion and sight in the training fold.
Insert raw, fitted or residual indicators at fixed network width."""

import numpy as np
from crocoiteeuclasestridecredit16 import ROOT, SEEDS, data, development, g, rotate, sample, torch, train
from crocoiteeuclasestridenet16 import GRID, grid

FILE = ROOT / "crocoiteeuclasestrideresidual-local.npz"
MODES = ("raw", "fitted", "residual", "rotate", "individual", "double")


def motion(z, t, u, mask):
    _, _, _, path = grid(z)
    x = path[:, :, :, :3].astype(float)
    delta = np.diff(x, axis=1)
    speed = np.linalg.norm(delta[:, :, :, :2], axis=3) / 32
    height = abs(delta[:, :, :, 2]) / 32
    with np.load(GRID) as b:
        np.testing.assert_array_equal(t, b["t"])
        np.testing.assert_array_equal(u, b["u"])
        h = b["x"]
        steps = np.zeros((*mask.shape[:2], 2))
        steps[t, u] = h[:, :, 11:13].max(1)
        seen = np.zeros(mask.shape[:2])
        seen[t, u] = h[:, :, 18].any(1) | h[:, :, 59].any(1)
    feats = [np.ones_like(seen), seen]
    for k in range(4):
        v = speed[:, k].clip(0, 1.5)
        feats.extend([v, (v > 0.05), (v > 0.5), (v > 0.8), height[:, k].clip(0, 1), path[:, k + 1, :, 11]])
    for k in (0, 2):
        v = speed[:, k : k + 2].mean(1)
        feats.extend([(v > c) for c in (0.2, 0.45, 0.6, 0.75, 0.9)])
    features = np.stack(feats, axis=2)
    assert np.isfinite(features).all()
    return features, steps


def regress(x, steps, live, tr):
    fits = []
    for m in tr:
        k = m[:, None] & live
        z = x[k]
        beta = np.linalg.solve(z.T @ z + 3 * np.eye(z.shape[1]), z.T @ steps[k])
        fits.append(beta)
    fitted = (
        (x.reshape(-1, x.shape[2]) @ np.concatenate(fits, 1)).reshape(*x.shape[:2], len(tr), 2).transpose(2, 0, 1, 3)
    )
    return fitted.clip(0, 1).astype("f")


def augment(values):
    v = torch.as_tensor(np.ascontiguousarray(values), device="cuda", dtype=torch.float32)
    index = torch.arange(len(v), device="cuda")[:, None]

    def apply(ix, batch):
        a = 3 * v[index, ix]
        rev = a.view(*ix.shape, 2, 5, 2).flip(2)
        batch[..., 11:13] = a.unsqueeze(3)
        batch[..., 52:54] = rev.unsqueeze(3).expand(-1, -1, -1, 5, -1, -1).flatten(2, 3)
        return batch

    return apply


def objective(truth, mode):
    if mode not in ("individual", "double"):
        return None
    target = torch.as_tensor(truth[..., 0], device="cuda")

    def extra(ix, hazard, logits):
        rate = hazard[..., 0]
        share = rate / rate.sum(3, keepdim=True).clamp_min(1e-12)
        err = share * logits[..., 0].sigmoid().unsqueeze(3) - target[ix]
        if mode == "individual":
            return 0.25 * err.square().sum() / 20
        x = err.reshape(*ix.shape, 2, 5, 5)
        return 0.5 * (x[:, :, 0] - x[:, :, 1].transpose(-1, -2)).square().sum() / 20

    return extra


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    x, y, mask, hp, i, truth, _, t, u = data(z)
    feat, steps = motion(z, t, u, mask)
    assert not x[:, :, :, [11, 12, 52, 53]].any()
    live = mask.any(2)
    perm = rotate(live)
    out = dict(steps=steps[t, u])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        fitted = regress(feat, steps, live, tr[:, i])
        true = np.broadcast_to(steps, fitted.shape).astype("f")
        residual = true - fitted
        wrong = np.take_along_axis(residual, perm[None, :, :, None], 2)
        out[split + "_forecast"] = fitted[te[:, i].argmax(0)[t], t, u]
        out[split + "_mean"] = np.stack([steps[k[:, None] & live].mean(0) for k in tr[:, i]])[te[:, i].argmax(0)[t]]
        for mode, values in zip(MODES, (true, fitted, residual, wrong, None, None), strict=True):
            fn = None if values is None else augment(values)
            penalty = objective(truth, mode)
            pp = []
            for seed in SEEDS:
                pp.append(
                    train(x, y, mask, hp, tr[:, i], te[:, i], (0.25, 0, 0), seed, augment=fn, edge_loss=penalty)[t, u]
                )
            out[split + "_" + mode] = np.mean(pp, axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
