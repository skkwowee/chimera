"""Estimate first opposing gun damage and gun death with team formation.

Use the North architecture with identical time windows, labels and
development groups. Retain the strong North quiet configuration and
replace its unused recent history slots with both players' position in
the formation and projected support against this specific opponent.
All fits also carry slots for directed travel costs and cue responses.
Blank removes all additions, path uses just navigation, shape adds
formation, team adds support, full adds cue responses. Compare to
shifting motion or cue timing, rotating responders, swapping covered
opponents, averaging formation across allies and reversing projected
lines. No held event is an input. Direct disables all auxiliary losses.
The hit head is unsupervised in direct, so never score it there.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS, tensor
from history16 import OUT
from northnet16 import SIZE, SPLITS, STEPS, Race, extra, prepare, read
from shoalgrid16 import FILE, REV
from torch.nn import functional as F

MAIN = ("team", "full", "blank")
TEST = ("path", "shape", "lag", "peer", "mismatch", "stale", "swap", "equal", "direct", "reverse", "round", "static")


def path(split, key):
    return OUT / f"shoalnet-{split}-{key}-local.npz"


def data():
    z = extra(read())
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(z["r"], b["r"])
    z["cue"] = np.zeros_like(z["cue"])
    return z, b


def design(z, b, key):
    form = b[key if key in ("lag", "peer") else "form"]
    cover = b["mismatch" if key == "mismatch" else "support"]
    react = b[{"swap": "swap", "stale": "prior"}.get(key, "react")]
    if key == "equal":
        t = form.reshape(len(form), 2, 5, 5, -1)
        den = z["valid"].reshape(len(form), 2, 5, 5).sum(2)[:, :, None, :, None]
        form = np.repeat(t.sum(2, keepdims=True) / den.clip(min=1), 5, 2).reshape(form.shape)
        form = form.astype("f") * z["valid"][:, :, None]
    path = b["paths"].copy()
    if key == "static":
        path[:, :, [7, 8]] = 0
    u = np.concatenate(
        [
            form * (key not in ("blank", "path")),
            cover * (key not in ("blank", "path", "shape")),
            react * (key in ("full", "swap", "stale")),
        ],
        2,
    )
    v = np.concatenate([path * (key != "blank"), u, u[:, REV]], 2)
    assert not v[~z["valid"]].any()
    if key == "reverse":
        z = dict(z, front=z["back"], paths=z["reverse"])
    return dict(z, action=v)


def predict(out):
    def risk(v):
        h = v.softmax(-1)
        surv = h[:, :, :, 50].cumprod(2)
        return h[:, :, :, :50] * F.pad(surv[:, :, :-1], (1, 0), value=1.0)[:, :, :, None]

    return torch.cat([risk(out[:, :, :4]), risk(out[:, :, 4:])], 2)


def one(data, key, seed):
    tr, te, x, ok, mu, scale, context, mean, std, labels, weight = data
    y, use, branch = labels
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (max(STEPS), SIZE)) for a in tr]))
    row = tensor(np.arange(n))[:, None]
    net = Race(n, x.shape[-1], context.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0026, weight_decay=0.08, fused=True)

    def batch(i):
        return net(((x[i] - mu) * scale).clamp(-5, 5), ok[i], ((context[i] - mean) * std).clamp(-5, 5))

    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    result = []
    for step, i in enumerate(idx.unbind(1), 1):
        opt.zero_grad(set_to_none=True)
        pred, q = batch(i)
        losses = -(F.log_softmax(pred, -1) * y[i]).sum(3)
        value = losses[:, :, :4].sum(2)
        if key != "direct":
            aux = F.binary_cross_entropy_with_logits((q * use[i]).sum(2), branch[i], reduction="none").sum(2)
            value = value + 0.55 * losses[:, :, 4:].sum(2) + 0.4 * aux * use[i].sum((2, 3))
        loss = (value * weight[row, i]).mean(1).sum()
        loss.backward()
        opt.step()
        if step in STEPS:
            net.eval()
            with torch.no_grad():
                parts = [predict(batch(j)[0]) for j in held.split(96, 1)]
                result.append(torch.cat(parts, 1)[loc][back].cpu().numpy())
            net.train()
    return result


def train(z, b, key, split):
    start = time.monotonic()
    data = prepare(design(z, b, key), key, split)
    use = data[1].any(0)
    out = {"r": z["r"][use]}
    runs = [one(data, key, seed) for seed in SEEDS]
    for k, step in enumerate(STEPS):
        p = np.stack([v[k] for v in runs]).mean(0)
        assert np.isfinite(p).all() and p.min() >= 0 and p[:, :4].sum((1, 2)).max() <= 1.00001
        assert not (p * ~z["valid"][use, None]).any()
        assert p[:, 4:].sum((1, 2)).max() <= 1.00001
        out["p" + str(step)] = p[:, :4]
        if key != "direct":
            out["hit" + str(step)] = p[:, 4:]
    np.savez(path(split, key), **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, b = data()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            train(z, b, key, split)
