"""Specialize response timing to eligible players with estimated sight.

Train only on updates with a possible unflashed screen contact and
evaluate on the same observable eligibility in each held panel.
Model the 17-way distribution and Zephyr's sequence with a specialized
network. Shrink rare components, use dropout and the same initial
logits regardless of fold. Compare direct and conditional forecasts.

Aim includes the current crosshair geometry. Trace also receives recent
visible motion, co-visibility with allies, and last known direction.
Share adds the team block to Aim. Simple removes all extra angles.
Drop_history keeps current geometry and removes previous sight flags.
Substitute and stale use Yarn's control flags. Independent omits the
conditional sequence objective. Long triples optimization steps.
Only the current and earlier player-limited covariates enter predictions.
All fits are development-only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from zephyrnet16 import DEVICE, OUT, SEEDS, SPLITS, Clock, create, tensor

MAIN = ("aim", "share", "trace", "independent")
TEST = ("simple", "drop_history", "substitute", "stale", "solo", "no_track", "long", "linear", "tight", "silent")
STEPS = 105
SIZE = 96


def path(s, key):
    return OUT / f"zephyrlens-{s}-{key}-local.npz"


def features(z, key, ids):
    name = {"drop_history": "current", "substitute": "other_open", "stale": "stale", "silent": "no_fire"}.get(
        key, "rhythm"
    )
    g = z["angle"][ids].copy()
    if key == "simple":
        g[:] = 0
    if key in ("drop_history", "aim", "share", "stale", "substitute"):
        g[:, 14:36] = 0
        g[:, 44:] = 0
        if key != "share":
            g[:, 36:44] = 0
    if key == "solo":
        g[:, 36:44] = 0
    if key == "no_track":
        g[:, 22:36] = 0
    x = z["x"][ids].copy()
    use = np.zeros(x.shape[1], bool)
    use[z["use_" + name]] = True
    x[:, ~use] = 0
    return np.column_stack([x, g])


class Lens(Clock):
    def __init__(self, n, w, key):
        super().__init__(n, w)
        self.kind = key
        self.skip = nn.Parameter(torch.zeros(n, w, 40, device=DEVICE))
        self.p = tensor(
            [
                1.0,
                -1.0,
                -0.7,
                -1.8,
                -0.9,
                -2.0,
                -1.5,
                -2.0,
                -1.3,
                0.0,
                -1.0,
                -2.0,
                -0.1,
                -0.2,
                -1.0,
                -1.4,
                -2.0,
                -2.2,
                -2.7,
                -2.8,
                -3.0,
                -3.0,
                -3.0,
                -3.0,
                -3.0,
                -3.0,
                -3.0,
                -3.0,
                0.0,
                0.0,
                -1.3,
                -1.5,
                -1.6,
                -1.9,
                0.0,
                0.0,
                -1.4,
                -2.0,
                0.0,
                0.0,
            ]
        )

    def forward(self, z, i):
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-4, 4)
        v = F.dropout(x, p=0.09, training=self.training)
        out = v @ self.skip + self.bias + self.p
        if self.kind != "linear":
            h = F.dropout(F.silu(v @ self.enc + self.b), p=0.40, training=self.training)
            a = F.dropout(F.silu(h @ self.combine + self.c), p=0.38, training=self.training)
            out = out + a @ self.out
        return out[:, :, :12], out[:, :, 12:29], out[:, :, 29:34], out[:, :, 34:38]


def prepare(z, s):
    ids = np.flatnonzero(z["seen"])
    demo = z["demo"][ids]
    tr = z[s + "_train"][:, demo]
    te = z[s + "_test"][:, demo]
    keep = te.any(1)
    tr, te = tr[keep], te[keep]
    assert tr.any(1).all() and not (tr & te).any() and (te.sum(0) <= 1).all()
    batches = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches.append(tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS * 3, SIZE)) for a in tr], 1)))
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
    mask = tensor(np.arange(m)[None, :] < te.sum(1)[:, None])
    order = tensor(np.argsort(np.where(te)[1]))
    data = {k: tensor(z[k][ids]) for k in ("clock", "response", "end", "tasks")}
    data["weight"] = tensor(np.ones(len(ids), "f"))
    return ids, tr, te, batches, held, mask, order, data


def run(z, s, k, prep):
    start = time.monotonic()
    ids, tr, te, batches, held, mask, order, data = prep
    x = features(z, k, ids)
    weights = tr.astype(float) / tr.sum(1, keepdims=True)
    mean = weights @ x
    floor = 0.40 if k == "tight" else 0.22
    scale = ((weights @ np.square(x) - mean**2).clip(min=floor**2)) ** -0.5
    u = dict(data, x=tensor(x), mean=tensor(mean.astype("f"))[:, None], scale=tensor(scale.astype("f"))[:, None])
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    kind = "direct" if k == "independent" else "joint"
    output = {}
    for seed, batch in zip(SEEDS, batches, strict=True):
        torch.manual_seed(seed)
        net = Lens(n, x.shape[1], k)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.16, fused=True)
        for i in batch[: STEPS * (3 if k == "long" else 1)].unbind(0):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(u, i, row, kind)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            for name, p in net.predict(u, held, kind).items():
                output[name] = output.get(name, 0) + p[mask][order].cpu().numpy() / len(SEEDS)
    for name, v in output.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if name in ("tick", "response", "end"):
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
    np.savez(path(s, k), idx=ids[te.any(0)], **output)
    print(s, k, round(time.monotonic() - start, 2), "s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z = create()
    for s in [args.split] if args.split else SPLITS:
        prep = prepare(z, s)
        for k in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, s, k, prep)


if __name__ == "__main__":
    main()
