"""A conditional second gun damage model for ten living or inactive slots.

Forecast every actor's next target and source alongside the first
unique timed exchange. Score the next distinct directed pair after
that one with an offset specific to the relationship between pairs.
The first attacker and victim are known only for the training loss.
At prediction, integrate all first-pair probabilities, including no
pair. An independent second head sees the same features and predicts
the second pair directly. Both heads include an outside category.
Keep the Maple 29-state fight and site, player and round losses.

Flat removes the seven relationship contrasts. Blank removes the
pair grid, leaving actor representations. Pose repeats the current
endpoint with movement and post-cue responses zeroed. Lag shifts
Maple history only. Wrong and team change the full extra pair block.
Still drops projections, speed and response. Quiet suppresses extra
reported cues and interactions, blind removes explicitly encoded
rival aim, unarmed drops the held item flags and projected readiness.
Solo omits both global damage tasks but retains the personal labels.
All controls leave core actor and team features available. This
development experiment uses spectator estimates at the pause.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from cedarnet16 import create
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from maplenet16 import Links
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import design
from sprucegrid16 import GRID, relations
from torch import nn
from torch.nn import functional as F

MAIN = ("reply", "flat", "pose")
TEST = ("wrong", "team", "blank", "lag", "still", "quiet", "blind", "solo", "unarmed")


def path(s, k):
    return OUT / f"sprucenet-{s}-{k}-local.npz"


def tokens(g, key):
    valid = g["valid"]
    x = g["grid"][:, :, :3] if key == "lag" else g["grid"][:, :, 1:]
    x = x.astype("f")
    v = g["block"].astype("f")
    if key == "pose":
        x[:] = x[:, :, 2:3].copy()
    if key in ("pose", "still"):
        x[..., 7] = 0
        x[..., 16:24] = 0
    if key == "still":
        v[:] = 0
    if key == "quiet":
        x[..., 8:16] = 0
        x[..., 19:] = 0
    if key == "blind":
        x[..., [2, 4, 9, 28, 31]] = 0
        v[..., 12:] = 0
    if key == "unarmed":
        x[..., [5, 6, 24, 29, 30, 31]] = 0
        v[..., 8:] = 0
    # Transitions into potential sight and changes of closest alignment.
    aim = x[..., 1] * x[..., 8]
    peak = aim.reshape(-1, 10, 5, 3).max(2, keepdims=True)
    lead = ((aim.reshape(-1, 10, 5, 3) == peak) & (peak > 0)).reshape(aim.shape)
    sight = x[..., 8]
    onset = sight[:, :, 1:] * (1 - sight[:, :, :-1])
    loss = (1 - sight[:, :, 1:]) * sight[:, :, :-1]
    switch = lead[:, :, 1:] & ~lead[:, :, :-1]
    change = np.concatenate(
        [onset, loss, switch, lead[:, :, 1:], aim[:, :, 1:], x[:, :, 1:, 29], x[:, :, 1:, 30], x[:, :, 1:, 31]], 2
    )
    y = np.concatenate([x.reshape(len(x), 50, -1), v, change], 2)
    if key == "blank":
        y[:] = 0
    if key == "wrong":
        y = y[np.arange(len(y))[:, None], g["swap"]]
    if key == "team":
        view = y.reshape(-1, 2, 5, 5, 128)
        count = valid.reshape(-1, 2, 5, 5).sum(2, keepdims=True)
        view[:] = view.sum(2, keepdims=True) / count.clip(min=1)[..., None]
    y *= valid[..., None]
    assert y.shape[-1] == 128 and np.isfinite(y).all()
    return y


class Reply(Links):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, "links")
        self.edge = nn.Parameter(torch.randn(n, 128, 24, device=DEVICE) * (1.5 / 128**0.5))
        self.pairs = tensor(relations())
        self.buckets = tensor(np.eye(7)[relations().clip(min=0)].reshape(2, 1250, 7))
        self.shift = tensor([0.0, -1.5, -1.5, -1.5, -1.5, -3.0, -3.0])
        self.origin = tensor([-6.0, -5.0])
        self.flat = key == "flat"
        self.solo_damage = key == "solo"

    def communicate(self, z, i, v):
        n, b = i.shape
        own, opp = (v @ self.players).reshape(n, b, 10, 48).chunk(2, -1)
        h = (z["edges"][i].reshape(n, b * 50, 128) @ self.edge).reshape(n, b, 50, 24)
        h = F.silu(h + own[:, :, self.from_slot] + opp[:, :, self.to_slot])
        out = (h.reshape(n, b * 50, 24) @ self.output).reshape(n, b, 50, 24)
        valid = z["valid"][i]
        logits = (out[..., :4] + self.bias_edge).masked_fill(~valid[..., None], -1e4)
        logits = F.pad(logits.reshape(n, b, 10, 5, 2, 2).permute(0, 1, 2, 4, 5, 3).flatten(-2), (0, 1))
        p = logits.softmax(-1)[..., :10].reshape(n, b, 10, 2, 2, 5).sum(4)
        first = (out[..., 4:6] + self.origin).masked_fill(~valid[..., None], -1e4)
        self.first = F.pad(first.transpose(-2, -1).flatten(-2), (0, 1))
        self.second = F.pad((out[..., 6] - 6).masked_fill(~valid, -1e4), (0, 1))
        self.candidate = (out[..., 7] - 2).masked_fill(~valid, -1e4)
        self.cond = out[..., 8:9] + (out[..., 9:16] + self.shift) * (not self.flat)
        mass = self.first.softmax(-1)[..., :100].reshape(n, b, 2, 10, 5).transpose(2, 3)
        pooled = (torch.cat([p, mass], 3) @ out[..., 16:].reshape(n, b, 10, 5, 8)).flatten(-2).reshape(n, b * 10, 32)
        return pooled @ self.feedback, logits

    def train_loss(self, z, y, i, row, col, pure):
        loss = super().train_loss(z, y, i, row, col, pure)
        if self.solo_damage:
            return loss

        def ce(raw, target):
            return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

        a, b = y["first"][i], y["second"][i]
        u = a % 50
        rel = self.pairs[u]
        extra = self.cond[row, col, u].gather(-1, rel.clamp_min(0))
        raw = F.pad((self.candidate + extra).masked_fill(rel < 0, -1e4), (0, 1))
        term = ce(self.first, a) + (a < 100) * ce(raw, b) + 0.6 * ce(self.second, b)
        return loss + 0.35 * (term * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        res = super().predict(z, i)
        if self.solo_damage:
            return res
        n, b = i.shape
        first = self.first.softmax(-1)
        rel = self.pairs
        extra = self.cond.gather(-1, rel.clamp_min(0).expand(n, b, 50, 50))
        raw = F.pad((self.candidate[:, :, None, :] + extra).masked_fill(rel < 0, -1e4), (0, 1))
        q = raw.softmax(-1)[..., :50]
        joint = q * first[..., :100].reshape(n, b, 2, 50).sum(2)[..., None]
        both = joint.reshape(n, b, 2, 1250).double()
        detail = (both.unsqueeze(-2) @ self.buckets).squeeze(-2).float()
        res.update(
            first=first,
            next_direct=self.second.softmax(-1),
            next_pair=joint.sum(2),
            types=detail.sum(2),
            side_types=detail,
        )
        return res


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Reply(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.train_loss(z, y, i, row, col, False)
        loss.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        parts = [net.predict(z, i) for i in held.split(64, 1)]
        return {k: torch.cat([u[k] for u in parts], 1)[loc][back].cpu().numpy() for k in parts[0]}


def run(z, a, c, g, s, key):
    start = time.monotonic()
    base = np.concatenate([z["base"], c["main"]], 2)
    prep = setup(design(dict(z, base=base), a, "joint"), "joint", s)
    prep[2].update(possible=tensor(a["possible"]), edges=tensor(tokens(g, key)), valid=tensor(g["valid"]))
    prep[3].update(
        fight=tensor(z["code"]), label=tensor(g["label"]), first=tensor(g["first"]), second=tensor(g["second"])
    )
    use = prep[1].any(0)
    pred = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.mean([p[k] for p in pred], 0) for k in pred[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k not in ("actor", "next_pair", "types", "side_types"):
            np.testing.assert_allclose(v.sum((1, 2) if k == "chain" else -1), 1, atol=1e-6)
    np.testing.assert_allclose(out["chain"].sum(2), out["site"], atol=1e-6)
    assert not out["actor"][~z["live"][use]].any()
    assert not out["fight"][~a["possible"][use]].any()
    assert not (out["edges"][..., :10].reshape(-1, 10, 2, 2, 5) * ~g["valid"][use].reshape(-1, 10, 1, 1, 5)).any()
    if key != "solo":
        np.testing.assert_allclose(out["types"].sum(1), out["next_pair"].sum(1), atol=1e-6)
        np.testing.assert_allclose(out["side_types"].sum(1), out["types"], atol=1e-6)
        assert (out["types"].sum(1) <= 1 - out["first"][:, -1] + 1e-6).all()
        assert not (out["next_pair"] * ~g["valid"][use]).any()
        assert not (out["next_direct"][:, :50] * ~g["valid"][use]).any()
    np.savez(path(s, key), r=z["r"][use], **out)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, a, c = create()
    with np.load(GRID) as f:
        g = dict(f)
    np.testing.assert_array_equal(z["r"], g["r"])
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, a, c, g, s, key)
