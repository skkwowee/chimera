"""Peridot. Can masking redundant actor histories during training help?

Ten-slot spectator models. Leave every feature available at evaluation.
Drop normalized channels together for a full wound, or independently
across actors. Test identical architecture and batches with and without
masking. Compare support cues and graph placement on the same risk set.
"""

import time

import numpy as np
import torch
from nephritegear16 import (
    BATCH,
    OUT,
    SEEDS,
    SPLITS,
    STEPS,
    Net,
    fraction,
    indices,
    load,
    targets,
    tensor,
)
from nephritegear16 import features as previous
from torch.nn import functional as F

MAIN = ("mask", "full", "compact", "actor", "direct")
TEST = (
    "heavy",
    "light",
    "bodyonly",
    "historyonly",
    "silent",
    "wrong",
    "motion",
    "physical",
    "misplaced",
    "delay",
    "norole",
    "free",
    "shuffle",
)


def path(s, k):
    return OUT / f"peridotnet-{s}-{k}-local.npz"


def features(z, k):
    x, g = previous(z, k)
    if k == "delay":
        x[:, :, 66:82] = previous(z, "start")[0][:, :, 66:82]
    if k == "compact":
        # Body, three deltas, recent event totals, personal sound,
        # maxima for both field-of-view and wall groups, then public and kit.
        prefix = x.shape[2] - 180
        assert prefix == 82
        for start in range(prefix, prefix + 160, 40):
            x[:, :, start + 20 : start + 40] = 0
        x[:, :, 42:48] = z["32_ten_events"].sum(3)
        x[:, :, 48:66] = 0
    if k == "shuffle":
        r = np.arange(len(x))[:, None, None]
        g = g[r, np.arange(20)[None, :, None], indices(z["ten_live"])[:, None, :]] * z["ten_live"][:, None, :]
    return x, g


def fit(x, g, live, ally, y, win, branch, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = Net(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    drop = dict(full=0, light=0.12, heavy=0.45).get(key, 0.28)
    width = x.shape[2]
    prob = torch.ones((1, 1, 1, width), device=x.device) * drop
    if key == "bodyonly":
        prob[:, :, :, 42:] = 0
    if key == "historyonly":
        prob[:, :, :, :42] = 0

    def forward(k):
        f = ((x[k] - mean) * scale).clamp(-4, 4)
        if net.training:
            keep = torch.rand((n, k.shape[1], 10 if key == "actor" else 1, width), device=x.device) >= prob
            f = f * keep / (1 - prob)
        return net(f, g[k], live[k], ally[k])

    weights = np.array([0.4, 0.4, 1, 0.35, 0.35, 0.4, 0.7, 0.7, 0.45, 0.8, 0.65, 0.25, 1.0], "f")
    pick = tensor(np.eye(11, dtype="f")[:, :10])
    diagonal = tensor(np.eye(10, dtype=bool))
    weight = tensor(weights)
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        score, value, first, later = forward(k)
        role = F.binary_cross_entropy_with_logits(score, y[k], reduction="none")
        targets = role * weight
        cost = ((targets[..., :12].sum(-1) + targets[..., 12] * (1 - y[k][..., 2]) * (key != "nohp")) * live[k]).sum(
            2
        ) / 8
        aux = F.binary_cross_entropy_with_logits(value, win[k], reduction="none")
        which = branch[k]
        chosen = pick[which]
        ll = -first.gather(-1, which[..., None]).squeeze(-1)
        risk = (later * chosen[..., None]).sum(2)
        log = F.binary_cross_entropy_with_logits(risk, y[k][..., 2], reduction="none")
        follow = (log * live[k] * (1 - chosen)).sum(2) * (which != 10)
        loss = (ll + follow + 0.9 * cost * (key != "norole")) * (key != "direct") + 0.35 * aux
        loss.mean(1).sum().backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            score, value, first, later = forward(k)
            conditional = later.sigmoid() * live[k].unsqueeze(2)
            conditional = conditional.masked_fill(diagonal, 1.0)
            preds.append(
                torch.cat(
                    [first.exp(), conditional.flatten(2), score[..., 12].sigmoid(), value.sigmoid()[..., None]], -1
                )
            )
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    args = (
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], fraction(z)[:, :, None]], 2).astype("f")),
        tensor(z["win"].astype("f")),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            start = time.monotonic()
            x, g = features(z, key)
            inputs = tensor(x), tensor(g)
            p = torch.stack([fit(*inputs, *args, tensor(targets(z)), split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"]].any()
            np.savez(path(s, key), r=z["r"], tick=z["tick"], v=z["v"], pred=p)
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
