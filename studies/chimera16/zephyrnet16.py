"""Player-view response timing, counterdamage, trades, survival and winning.

On each development panel, train independent models by fold. Score
the 17-way time distribution, then response conditional on time and
survival/winner conditional on the two. All 340 states are averaged
for forecasts. No future event enters a test input. Direct averages
independent tasks sharing an encoder. Trace also trains the sequence.
Compare against a direct winner-only fit and a strict series of controls.
Only estimated visible contacts contribute to the extra geometry.

Plain uses Yarn's current and previous contact flags. Present adds
current visible geometry. Trace uses all geometry, including aim toward
the last sampled visible position. Now omits both previous screen
presence and all extra temporal geometry. Solo removes shared teammate
geometry. No_track removes same-target tracking features. Peer and
stale replace the earlier flag only in the plain model. No_fire drops
the recent friendly shot block. Round reweights each round equally and
focus upweights current possible contact. Clock weights are uniform
over eligible player updates by default. Run each panel or all at once.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from torch import nn
from torch.nn import functional as F
from zephyrgrid16 import FILE, SPLITS

MAIN = ("plain", "present", "trace", "direct")
TEST = ("now", "solo", "no_track", "peer", "stale", "no_fire", "round", "focus", "winner")
SIZE = 192
STEPS = 320


def path(s, k):
    return OUT / f"zephyrnet-{s}-{k}-local.npz"


def create():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(OUT / "zephyrview-local.npz") as f:
        for k in ("r", "e", "i", "age"):
            np.testing.assert_array_equal(z[k], f[k])
        z["angle"] = f["x"]
    assert z["angle"].shape == (len(z["r"]), 50)
    return z


def columns(z, key):
    spec = {"now": "current", "peer": "other_open", "stale": "stale", "no_fire": "no_fire"}.get(key, "rhythm")
    use = z["use_" + spec]
    # Fixed width and common initial weights for overlapping input channels.
    f = z["x"].copy()
    mask = np.zeros(f.shape[1], bool)
    mask[use] = True
    f[:, ~mask] = 0
    geom = z["angle"].copy()
    if key in ("plain", "peer", "stale"):
        geom[:] = 0
    if key in ("now", "present"):
        geom[:, 14:] = 0
    if key == "solo":
        geom[:, 36:44] = 0
    if key == "no_track":
        geom[:, 22:36] = 0
    return np.concatenate([f, geom], 1)


class Clock(nn.Module):
    def __init__(self, n, w):
        super().__init__()

        def matrix(a, b, scale=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (scale / a**0.5))

        def zero(*shape):
            return nn.Parameter(torch.zeros(n, *shape, device=DEVICE))

        self.enc = matrix(w, 64)
        self.b = zero(1, 64)
        self.combine = matrix(64, 48)
        self.c = zero(1, 48)
        self.out = matrix(48, 40, 0.25)
        self.bias = zero(1, 40)
        self.link = zero(17, 5)
        self.clock = zero(17, 4)
        self.price = zero(5, 4)
        self.interact = zero(17, 5, 4)
        self.register_buffer(
            "p",
            tensor(
                [-1.8, -4.0, -3.0, -2.0, -3.2, -4.5, -3.6, -4.0, -3.0, 0.0, -2.5, -3.2]
                + [-4.5] * 16
                + [0.0, 0.0, -3.3, -4.0, -4.0, -4.0, 0.0, 0.0, -2.6, -4.0, 0.0, 0.0]
            ),
        )

    def forward(self, z, i):
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-6, 6)
        u = F.dropout(F.silu(x @ self.enc + self.b), p=0.15, training=self.training)
        v = F.dropout(F.silu(u @ self.combine + self.c), p=0.18, training=self.training)
        out = v @ self.out + self.bias + self.p
        return out[:, :, :12], out[:, :, 12:29], out[:, :, 29:34], out[:, :, 34:38]

    def loss(self, z, i, row, key):
        a, b, c, d = self(z, i)

        def ce(p, y):
            return -F.log_softmax(p, -1).gather(-1, y[..., None]).squeeze(-1)

        y = z["tasks"][i]
        direct = F.binary_cross_entropy_with_logits(a, y, reduction="none")
        cost = direct[:, :, 9]
        if key != "winner":
            cost = cost + 0.4 * direct.sum(2)
        if key not in ("direct", "winner"):
            j = z["clock"][i]
            k = z["response"][i]
            nxt = c + self.link[row, j]
            end = d + self.clock[row, j] + self.price[row, k] + self.interact[row, j, k]
            cost = cost + ce(b, j) + ce(nxt, k) + ce(end, z["end"][i])
        return (cost * z["weight"][i]).mean(1).sum()

    def predict(self, z, i, key):
        a, b, c, d = self(z, i)
        ans = dict(direct=a.sigmoid())
        if key in ("direct", "winner"):
            return ans
        tick = b.softmax(-1)
        resp = tick[..., None] * (c[:, :, None] + self.link[:, None]).softmax(-1)
        last = d[:, :, None, None] + self.clock[:, None, :, None] + self.price[:, None, None] + self.interact[:, None]
        state = resp[..., None] * last.softmax(-1)
        ans.update(
            tick=tick,
            response=resp.sum(2),
            end=state.sum((2, 3)),
            hit_survive=state[:, :, :, 3:, :2].sum((2, 3, 4)),
            trade_win=state[:, :, :, 4, 1::2].sum((2, 3)),
        )
        return ans


def prepare(z, s):
    tr = z[s + "_train"]
    te = z[s + "_test"]
    demo = z["demo"]
    n = len(tr)
    train = tr[:, demo]
    test = te[:, demo]
    assert (test.sum(0) <= 1).all()
    positions = [np.flatnonzero(v) for v in train]
    batches = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches.append(tensor(np.stack([g[rng.integers(len(g), size=(STEPS, SIZE))] for g in positions], 1)))
    width = test.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(row), width) for row in test]))
    loc = tensor(np.arange(width))[None, :] < tensor(test.sum(1))[:, None]
    order = tensor(np.argsort(np.where(test)[1]))
    weights = tr.astype("f") / train.sum(1, keepdims=True)
    # Compute moments once per demo and combine only on training demos.
    all_ = np.concatenate([z["x"], z["angle"]], 1)
    blocks = [all_[demo == j] for j in range(tr.shape[1])]
    avg = weights @ np.stack([a.sum(0, dtype=float) for a in blocks])
    sq = weights @ np.stack([(a * a).sum(0, dtype=float) for a in blocks])
    data = {k: tensor(z[k]) for k in ("clock", "response", "end", "tasks")}
    data.update(mean=avg.astype("f"), scale=tensor(((sq - avg**2).clip(min=0.12**2) ** -0.5).astype("f"))[:, None])
    return n, batches, held, loc, order, np.flatnonzero(test.any(0)), data


def run(z, s, key, prep):
    start = time.monotonic()
    n, batches, held, loc, order, ids, data = prep
    feat = columns(z, key)
    # Inactive columns have zero mean also.
    mu = data["mean"] * np.any(feat != 0, axis=0)
    w = np.ones(len(feat), "f")
    if key == "focus":
        w[z["seen"]] = 4
    if key == "round":
        w = 1 / np.bincount(z["group"])[z["group"]]
    u = dict(data, x=tensor(feat), mean=tensor(mu)[:, None], weight=tensor((w / w.mean()).astype("f")))
    row = tensor(np.arange(n))[:, None]
    output = {}
    for seed, batch in zip(SEEDS, batches, strict=True):
        torch.manual_seed(seed)
        net = Clock(n, feat.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.08, fused=True)
        for i in batch.unbind(0):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(u, i, row, key)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            parts = [net.predict(u, j, key) for j in held.split(384, 1)]
            for name in parts[0]:
                pred = torch.cat([p[name] for p in parts], 1)[loc][order].cpu().numpy()
                output[name] = output.get(name, 0) + pred / len(SEEDS)
    for name, p in output.items():
        assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 + 1e-6
        if name in ("tick", "response", "end"):
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.savez(path(s, key), idx=ids, **output)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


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
