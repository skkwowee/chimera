"""How much pair identity supervision helps after conditioning on event type? Development only."""

from functools import partial

import numpy as np
import torch
from worldrevgate16 import build, compare, main


def train(x, rows, index, target, labels, masks, direct):
    n = len(target)
    observed = target[rows]
    active = target != 200
    group = (
        (labels[rows, index % 100] == labels[rows, observed % 100]) & (index // 100 == observed // 100) & active[rows]
    )
    exact = index == observed
    attacker = group & (index % 100 // 10 == observed % 100 // 10)
    victim = group & (index % 10 == observed % 10)
    names = ["group", "attacker", "victim", "half", "full"]
    accepts = np.stack([group, attacker, victim, group, exact])
    for a in accepts:
        np.testing.assert_array_equal(np.bincount(rows[a], minlength=n) > 0, active)
        assert a[exact].all()
    np.testing.assert_array_equal(np.bincount(rows[exact], minlength=n), active)

    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float64)

    z = gpu(x)
    g = torch.as_tensor(rows, device="cuda")
    allowed = gpu(accepts)
    exact_tensor = gpu(exact)
    residual = gpu(~active)
    lam = gpu([0, 0, 0, 0.5, 0])[:, None]
    penalty = gpu([0.01] + [2.0] * (x.shape[1] - 1))
    pred = np.zeros((len(names), n, 201))
    # Independent batched inverse BFGS with Armijo backtracking.
    for start in range(0, len(masks), 4):
        batch = masks[start : start + 4]
        w = gpu(np.stack([tr for tr, _ in batch]))
        m = len(batch)
        beta = z.new_zeros((len(names), m, x.shape[1]))
        beta[:, :, 0] = -3
        eye = torch.eye(x.shape[1], device="cuda", dtype=z.dtype)
        h = eye.expand(*beta.shape, -1) * 0.003

        def evaluate(b, w=w, m=m):
            logits = b @ z.T
            rate = logits.exp()

            def pool(tensor):
                return tensor.new_zeros((len(names), m, n)).index_add_(2, g, tensor)

            den = 1 + pool(rate)
            selected = rate * allowed[:, None]
            mass = pool(selected) + residual
            loss = den.log() - (1 - lam[:, :, None]) * mass.log() - lam[:, :, None] * pool(logits * exact_tensor)
            grad = (
                rate / den[:, :, g] - (1 - lam[:, :, None]) * selected / mass[:, :, g] - lam[:, :, None] * exact_tensor
            )
            return (loss * w).sum(2) + 0.5 * (penalty * b.square()).sum(2), (grad * w[:, g]) @ z + b * penalty

        val, grad = evaluate(beta)
        for _step in range(300):
            done = grad.abs().amax(2) < 1e-5
            if done.all():
                break
            move = -(h @ grad.unsqueeze(-1)).squeeze(-1)
            move[done] = 0
            for _ in range(30):
                v, ng = evaluate(beta + move)
                ok = (v <= val + 1e-4 * (move * grad).sum(2)) | done
                if ok.all():
                    break
                move[~ok] *= 0.5
            else:
                raise RuntimeError("line search")
            diff = ng - grad
            curvature = (move * diff).sum(2)
            rho = curvature.clamp_min(1e-14).reciprocal()[:, :, None, None]
            outer = move.unsqueeze(-1)
            a = eye - rho * outer * diff.unsqueeze(-2)
            nh = a @ h @ a.transpose(-1, -2) + rho * outer * move.unsqueeze(-2)
            h = torch.where((curvature > 1e-14)[:, :, None, None], nh, h)
            beta += move
            val, grad = v, ng
        assert grad.abs().max() < 1e-5
        print(start, _step, flush=True)
        rate = (beta @ z.T).exp()
        den = 1 + rate.new_zeros(len(names), m, n).index_add_(2, g, rate)
        pr = (rate / den[:, :, g]).cpu().numpy()
        for j, (_, te) in enumerate(batch):
            q = te[rows]
            pred[:, rows[q], index[q]] = pr[:, j, q]
            pred[:, te, 200] = den[:, j, te].reciprocal().cpu().numpy()
    np.testing.assert_allclose(pred.sum(2), 1)
    np.testing.assert_allclose(pred[-1], direct, atol=2e-5)
    forecasts = dict(zip(names, pred, strict=True))
    pairs = [
        ("full", "group"),
        ("full", "attacker"),
        ("full", "victim"),
        ("attacker", "group"),
        ("victim", "group"),
        ("half", "full"),
    ]
    return forecasts, pairs


if __name__ == "__main__":
    main(prepare=partial(build, extension=partial(compare, supervision=train)), quarter=True, prefix="worldrevlabel16")
