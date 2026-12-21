"""Can the joint site forecast respect the ten individual trajectories?

Keep Wake's player forecasts and training protocol. Given play continues
without a plant, approximate each player's presence by removing the
plant/end survivor state and renormalizing. Death at an ended round
cannot be distinguished this way, so this is only an approximation.
Convolve five Bernoulli probabilities per side. For the current holder
to be in the area, predict their own arrival, then compare the count
of other attackers with defenders. Allow a small amount of reassignment.
Without a carrier use a diffuse prior among configurations with Ts.
Use this as a log prior on the four continuing site outcomes. Recenter
within the block for every fight branch so the prior itself cannot
alter the total mass on playing, planting or either side winning.
All observations are from development. No future states enter features.

Half and full vary the weight, pack adds a count score, and count trains
only the added count loss with no structural link. Frozen blocks the
gradient down the structural link. Uniform removes the holder identity
from that link, peer reassigns it cyclically among living Ts and flat
removes the count comparison. Binary uses the marginal actor head.
Other controls substitute older motion, relocate estimated cues among
teammates, use team summaries or change training weights.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import SEEDS, tensor
from history16 import OUT
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import design
from torch.nn import functional as F
from wakenet16 import features
from wakesite16 import Forecast as Wake
from wakesite16 import inputs

MAIN = ("half", "full", "pack")
TEST = ("count", "frozen", "uniform", "peer", "flat", "binary", "back", "swap", "team", "round")


def path(split, key):
    return OUT / f"yarnnet-{split}-{key}-local.npz"


def convolve(p):
    # Poisson binomial distribution with exactly five possible members.
    u = p[..., :1]
    q = torch.cat([1 - u, u], -1)
    for h in range(1, 5):
        u = p[..., h : h + 1]
        q = F.pad(q * (1 - u), (0, 1)) + F.pad(q * u, (1, 0))
    return q


class Forecast(Wake):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, "readout")
        self.method = key
        self.register_buffer("enough", tensor(np.tri(6, dtype="f")))

    def census(self, z, i, fate, actor):
        p = fate.softmax(-1)
        near = p[..., 3] / (1 - p[..., 1]).clamp_min(1e-6)
        if self.method == "binary":
            near = actor[..., 0].sigmoid()
        near = near.clamp(0.0001, 0.9999) * z["live"][i]
        carrier = z["carry"][i][..., :5]
        if self.method == "peer":
            carrier = z["peer"][i][..., :5]
        if self.method == "uniform":
            carrier = carrier * 0
        # Third row is the T count excluding the current holder.
        both = near.reshape(*i.shape, 2, 5)
        other = near[..., :5] * (1 - carrier)
        count = convolve(torch.cat([both, other[..., None, :]], -2))
        empty = count[..., 0, 0]
        held = (near[..., :5] * carrier).sum(-1)
        active = carrier.sum(-1)
        # Approximate a different holder as 7% of remaining occupied
        # scenarios, or 35% if the object is currently on the ground.
        any_t = 1 - empty
        carry = 0.93 * held + (0.07 * active + 0.35 * (1 - active)) * any_t
        edge = ((count[..., 2, :, None] * count[..., 1, None, :]) * self.enough).sum((-2, -1))
        if self.method == "flat":
            edge = edge * 0 + 0.5
        prior = torch.stack([empty, any_t - carry, carry * (1 - edge), carry * edge], -1)
        return count[..., :2, :], prior.clamp_min(0.0005)

    def forward(self, z, i):
        a, f, s, d, v, fate = super().forward(z, i)
        if self.method != "count":
            _, prior = self.census(z, i, fate, a)
            if self.method == "frozen":
                prior = prior.detach()
            left = s[..., :4]
            adjusted = left + (0.5 if self.method == "half" else 1.0) * prior.log()[:, :, None, :]
            adjusted = adjusted + left.logsumexp(-1, keepdim=True) - adjusted.logsumexp(-1, keepdim=True)
            s = torch.cat([adjusted, s[..., 4:]], -1)
        return a, f, s, d, v, fate

    def train_loss(self, z, y, i, row, col, pure):
        a, f, s, d, v, fate = self(z, i)

        def ce(raw, target):
            return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

        target = y["target"][i]
        main = ce(d, target)
        if not pure:
            seen = y["known"][i]
            j, k = y["fight"][i], y["site"][i]
            nxt = (v + self.price()[row, j] + self.sy[row, k]).masked_fill(~self.allowed[k], -1e4)
            follow = ce(s[row, col, j], k) + ce(nxt, target)
            personal = F.binary_cross_entropy_with_logits(a, y["aux"][i], reduction="none")
            base = personal[:, :, :, :4].sum(3)
            if self.extend:
                base = base + 0.6 * personal[:, :, :, 4:].sum(3)
            base = base + 0.5 * ce(fate, y["fate"][i])
            if self.method in ("count", "pack"):
                count, _ = self.census(z, i, fate, a)
                num = y["aux"][i][..., 0].reshape(*i.shape, 2, 5).sum(-1).long()
                nll = -count.gather(-1, num[..., None]).squeeze(-1).clamp_min(1e-7).log().sum(-1)
                follow = follow + 0.35 * (k < 4) * nll
            aux = (base * z["live"][i]).sum(2)
            main = main + ce(f, j) * 0.55 + seen * (follow + 0.20 * aux)
        return (main * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        a, f, s, d, v, fate = self(z, i)
        cond = (v[:, :, None, None] + self.price()[:, None, :, None] + self.sy[:, None, None]).masked_fill(
            ~self.allowed, -1e4
        )
        q = f.softmax(-1)
        joint = q[..., None] * s.softmax(-1)
        chain = (joint[..., None] * cond.softmax(-1)).sum(2)
        count, prior = self.census(z, i, fate, a)
        return dict(
            count=count,
            mechanism=prior / prior.sum(-1, keepdim=True),
            actor=a.sigmoid() * z["live"][i, ..., None],
            site=joint.sum(2),
            fate=fate.softmax(-1) * z["live"][i, ..., None],
            fight=q,
            direct=d.softmax(-1),
            chain=chain,
            byfight=(s.softmax(-1)[..., None] * cond.softmax(-1)).sum(3),
        )


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Forecast(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.train_loss(z, y, i, row, col, key == "pure")
        loss.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        parts = [net.predict(z, i) for i in held.split(64, 1)]
        return {
            k: torch.cat([u[k] for u in parts], 1)[loc][back].cpu().numpy()
            for k in parts[0]
            if (key != "pure" or k == "direct") and (key != "smooth" or k != "fate")
        }


def run(z, a, split, key):
    start = time.monotonic()
    prep = setup(design(z, a, key), key, split)
    prep[2]["possible"] = tensor(a["possible"])
    prep[3]["fate"] = tensor(a["fate"])
    if key == "peer":
        from gapfresh16 import rotate

        c = z["carrier"]
        other = c[np.arange(len(c))[:, None], rotate(z["live"])] & z["live"]
        np.testing.assert_array_equal(other.sum(1), c.sum(1))
        prep[2]["peer"] = tensor(other.astype("f"))
    if key != "coarse":
        prep[3]["fight"] = tensor(z["code"])
    mask = prep[1].any(0)
    runs = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k == "fate":
            np.testing.assert_allclose(v.sum(2), z["live"][mask], atol=1e-6)
        elif k == "count":
            np.testing.assert_allclose(v.sum(-1), 1.0, atol=1e-6)
        elif k != "actor":
            np.testing.assert_allclose(v.sum(-1) if k == "byfight" else v.reshape(len(v), -1).sum(1), 1.0, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["chain"].sum(2), out["site"], atol=1e-6)
        if key != "coarse":
            assert not out["fight"][~a["possible"][mask]].any()
        assert not out["actor"][~z["live"][mask]].any()
    np.savez(path(split, key), r=z["r"][mask], **out)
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
    z, a, b = inputs()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            src = "dist"
            v = features(z, dict(b, site=b[src]), "joint")
            run(v, a, split, key)
