"""Jarrah · isolate the value of identifying a responder in training.

Strict primary fixed before scoring. Held trade Brier at every regular
Iroko clock for Role versus Pool. Preserve all predicted killer, victim,
time and no-death probabilities exactly across comparisons. Both fits
share an architecture, inputs and action supervision. Role fits a
conditional categorical distribution on one of five teammates or none,
then survival for the named trader. Pool marginalizes the identity in
that likelihood, training only on none, traded and lived, traded and died.
Both mask dead players and the victim. Both can weight any available
responder using full geometry. At test time every candidate kill in
the first second or later is integrated, even if no one actually dies.

Outputs at every pause are unconditional joint probabilities that an
identified opposing kill occurs first and the given teammate trades,
trades and lives, fires, has contact in either direction, hits the
killer or dies. The four auxiliary targets are individual marginals.
They can overlap and need not agree with the trade predictions. Also
store conditional predictions on observed first kills to diagnose where
the errors arise. These diagnostics are unavailable at forecast time.
Strict, teams and maps reuse the opening model's own folds. Single
removes auxiliary labels. Flat ties onset times. Other rotates all
responder inputs, including the original victim, within the living side.
Only held development examples. No independent panel used.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK
from irokonet16 import path as prior
from jarrahbank16 import cache, inputs
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("role", "pool", "single")
CONTROL = ("flat", "bare", "other", "mute", "earlier", "team", "still", "flip", "side", "no_eye")
STEPS = 108
BATCH = 48


def path(s, key):
    return OUT / f"jarrahnet-{s}-{key}-local.npz"


class Answer(nn.Module):
    def __init__(self, n, key):
        super().__init__()
        self.key = key

        def weight(i, j, scale=1):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (scale / i**0.5))

        def bias(j):
            return nn.Parameter(torch.zeros(n, 1, j, device=DEVICE))

        self.w = weight(96, 32)
        self.b = bias(32)
        self.c = weight(32, 16, 0.8)
        self.d = bias(16)
        self.head = weight(16, 16, 0.45)
        self.direct = weight(32, 16, 0.28)
        self.offset = bias(16)
        self.base = tensor([-3.2, 2.2, -1.2, -1.3, -2.8, -2.2])

    def forward(self, x, ok):
        n, m = ok.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.w + self.b), 0.32, self.training)
        h = a @ self.direct + F.silu(a @ self.c + self.d) @ self.head + self.offset
        p = h.view(n, m, 5, 2, 8)[..., :6].transpose(2, 3) + self.base
        if self.key == "flat":
            p = p.mean(2, keepdim=True).expand_as(p)
        return p

    def loss(self, p, ok, q, y):
        when, who, survived = q.unbind(2)
        logits = p.gather(2, when[..., None, None, None].expand(-1, -1, 1, 5, 6)).squeeze(2)
        rate, life = logits[..., 0], logits[..., 1]
        raw = F.pad(rate.masked_fill(~ok, -1e4), (0, 1))
        logp = F.log_softmax(raw, 2)
        alive = F.logsigmoid(life * (survived[:, :, None] * 2 - 1))
        response = logp[..., :5] + alive
        if self.key == "pool":
            prob = response.logsumexp(-1)
        else:
            prob = response.gather(2, who.clamp(max=4).unsqueeze(-1)).squeeze(-1)
        loss = -torch.where(who == 5, logp[..., 5], prob)
        if self.key != "single":
            aux = F.binary_cross_entropy_with_logits(logits[..., 2:], y, reduction="none")
            loss = loss + 0.5 * (aux.sum(-1) * ok).sum(-1) / ok.sum(-1).clamp(min=1)
        return loss.mean(1).sum()

    def predict(self, x, ok):
        p = self(x, ok)
        rate = p[..., 0].masked_fill(~ok[:, :, None], -1e4)
        trade = F.pad(rate, (0, 1)).softmax(-1)[..., :5]
        safe = trade * p[..., 1].sigmoid()
        aux = p[..., 2:].sigmoid() * ok[:, :, None, :, None]
        return torch.cat([trade[..., None], safe[..., None], aux], -1)


def design(d, t, s, obs, lookup):
    event, y, q, ix = obs
    b, u = lookup
    tr, te = folds(d, t["r"], s)
    training = tr[:, ix]
    assert training.sum(1).min() > 1000
    fold = te.argmax(0)[b]
    ids = np.argsort(fold, kind="stable")
    counts = np.bincount(fold)
    begin = np.cumsum(counts) - counts
    # Padded evaluation batches differ across folds. Restore original
    # order using a gather, so padding cannot add mass to a real row.
    ranks = np.arange(len(ids)) - np.repeat(begin, counts)
    loc = np.empty_like(ids)
    loc[ids] = ranks
    schedule = []
    for start in range(0, counts.max(), 1536):
        length = min(1536, counts.max() - start)
        idx = begin[:, None] + np.minimum(start + np.arange(length), counts[:, None] - 1)
        schedule.append(tensor(ids[idx]))
    with np.load(prior(s, "sequence")) as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        pred = f["pred"]
    joint = pred[:, 109:209].reshape(-1, 10, 2, 5).transpose(0, 1, 3, 2).reshape(-1, 50, 2)
    weights = joint[b, u]
    np.testing.assert_allclose(np.bincount(b, weights.sum(-1)), 1 - pred[:, 21], atol=1.0e-6)
    return training, schedule, tensor(fold), tensor(loc), tensor(weights), tensor(b), tensor(u)


def fit(t, data, obs, plan, key, model_type=Answer):
    event, y, q, ix = obs
    train, schedule, fold, loc, weights, b, u = plan
    n = len(train)
    x = inputs(data, key)
    valid = data[-1]
    values = x[event].float()
    ok = valid[event]
    w = (tensor(train.astype("f"))[:, :, None] * ok).flatten(1)
    mu, sd = standard(values.flatten(0, 1), w)

    def standardize(v):
        return ((v - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4)

    total = torch.zeros((len(b), 5, 6), device=DEVICE)
    actual = torch.zeros((len(event), 5, 6), device=DEVICE)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = model_type(n, key)
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.28, fused=True)
        draw = tensor(np.stack([rng.choice(np.flatnonzero(row), (STEPS, BATCH)) for row in train]))
        for k in draw.unbind(1):
            opt.zero_grad(set_to_none=True)
            p = model(standardize(values[k]), ok[k])
            model.loss(p, ok[k], q[k], y[k]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            rows = [model.predict(standardize(x[k].float()), valid[k]) for k in schedule]
            cond = torch.cat(rows, 1)[fold, loc]
            actual += cond[event, q[:, 0]]
            total += (cond * weights[:, :, None, None]).sum(1)
            del rows, cond
    actual /= len(SEEDS)
    total /= len(SEEDS)
    assert torch.isfinite(total).all() and torch.isfinite(actual).all()
    assert not total[~valid].any() and not actual[~ok].any()
    assert (actual[..., 0].sum(1) <= 1.000001).all()
    if model_type is Answer:
        assert (total[..., 1] <= total[..., 0]).all()
    else:
        assert (actual[..., :2].sum((1, 2)) <= 1.000001).all()
    # Group over all victim and killer slots per side. Five responder
    # slots remain on the victim's team.
    mass = torch.zeros((len(t["r"]), 50, 5, 6), device=DEVICE)
    mass[b, u] = total
    mass = mass.view(len(t["r"]), 2, 25, 5, 6).sum(2).flatten(1, 2)
    result = mass.cpu().numpy()
    if key == "single":
        result = result[:, :, :2]
        actual = actual[:, :, :2]
    assert (result[:, :, 0].sum(1) <= 1.000001).all() and not result[~t["live"]].any()
    return result, actual.cpu().numpy()


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    data, obs, lookup = cache(t)
    for s in SPLITS:
        plan = design(d, t, s, obs, lookup)
        for key in MAIN + (CONTROL if s == "strict" else ()):
            ts = time.monotonic()
            result, actual = fit(t, data, obs, plan, key)
            np.savez(path(s, key), r=t["r"], pred=result, ix=obs[-1], cond=actual)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
