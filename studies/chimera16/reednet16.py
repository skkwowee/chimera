"""Joint 5s gunfight sequence, site transition and 15s outcome.

Reuse Quay at the pause and Oak's hidden layers and training samples.
Break each of its five fight states into timing and reply alternatives
from Keel. Fit a normalized 29-way distribution with shared effects
for opening side and survival, then site and eventual value conditional
on the branch. Suppress a second kill if the first victim is the last
opponent. Posterior predictions marginalize the 203 branches, never
using a held realized path. Direct-only fits on Quay already use the
same inputs. All fits and refits use development games.

Auxiliary player heads cover proximity, death, sustained C4 input, gap,
gun HP given and taken within three seconds, opening kill and trade.
The last two targets use the same competing first kills as the branches.
A trade means the unique second gun kill on that opener within 128
ticks. Ambiguous first kills join the outside state. Timing splits at
tick 64. Reply and survival are observed through tick 320.

Coarse retains five states with all eight player tasks. Four keeps
Quay's four tasks with 29 states. Flat gives the detailed states a
shared continuation within each coarse outcome. The cue controls alter
the historical Oak and Pine action blocks only. Movement controls change
the added physical approach and basic path rates. Other inputs remain.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from keelnet16 import REPLY
from oakgrid16 import FIGHT
from oaknet16 import SIZE, SPLITS, STEPS, Race, setup
from quaynet16 import design as old
from quaynet16 import inputs as quay
from torch import nn
from torch.nn import functional as F

MAIN = ("joint", "round")
TEST = ("coarse", "four", "flat", "swap", "lag", "quiet", "wrong", "back", "team")
RESPONSE = np.r_[0, np.tile(REPLY, 4)]
SIDE = np.r_[0, np.repeat([1, 2, 1, 2], 7)]
EARLY = (np.arange(29) > 0) & (np.arange(29) <= 14)


def path(split, key):
    return OUT / f"reednet-{split}-{key}-local.npz"


def inputs():
    z, a = quay()
    r = z["r"]
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, :, 0]
    valid = np.arange(10) // 5 != np.arange(10)[:, None] // 5
    hits = (gun > 0) & (gun <= 192) & valid
    aux = np.concatenate([a["aux"], hits.any(2)[:, :, None], hits.any(1)[:, :, None], z["aux"][:, :, 2:]], 2)
    assert not aux[~z["live"]].any()
    count = z["live"].reshape(len(r), 2, 5).sum(2)
    possible = (RESPONSE == 0) | (count[:, SIDE % 2] > 1)
    assert possible[np.arange(len(r)), z["code"]].all()
    np.testing.assert_array_equal(aux[:, :, 7].any(1), RESPONSE[z["code"]] == 2)
    np.testing.assert_array_equal(aux[:, :, 6].any(1), z["code"] > 0)
    np.testing.assert_array_equal(FIGHT[z["code"]], z["fight"])
    print("tasks", aux.sum((0, 1)), flush=True)
    return z, dict(a, aux=aux, possible=possible)


def design(z, a, key):
    history = {"swap": "reactother", "lag": "reactold"}.get(key, "react")
    block = a[history] * (key != "quiet")
    if key == "team":
        live = z["live"].reshape(-1, 2, 5)

        def pool(v):
            q = v.reshape(len(v), 2, 5, -1).sum(2) / live.sum(2)[:, :, None]
            return np.repeat(q, 5, axis=1).astype("f") * z["live"][:, :, None]

        z = dict(z, action=pool(z["action"]))
        block = pool(block)
    return old(z, dict(a, react=block), {"wrong": "displaced", "back": "geo"}.get(key, "joint"))


class Sequence(Race):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, key)
        self.coarse = key == "coarse"
        self.full = key not in ("flat", "coarse")
        self.extend = key != "four"
        self.local0 = tensor([-2.0, -3.0, -3.4, -5.6, -2.9, -2.9, -3.4, -5.6])
        self.branch_site = nn.Parameter(torch.zeros(n, 29, 7, device=DEVICE))
        self.branch_pay = nn.Parameter(torch.zeros(n, 29, 6, device=DEVICE))
        self.group = tensor(FIGHT)
        # One reference logit is fixed within each group. The other
        # 24 use previously unused columns in the same output layer.
        ratios = np.r_[
            1.0, np.repeat([0.22, 0.22, 0.78, 0.78], 7) * np.tile([1.0, 0.09, 0.24, 0.05, 0.18, 0.12, 0.05], 4)
        ]
        prior = ratios / np.bincount(FIGHT, weights=ratios)[FIGHT]
        free = np.ones(29, bool)
        for j in range(5):
            q = np.where(j == FIGHT, prior, 0)
            free[q.argmax()] = False
        self.index = tensor(np.where(free, free.cumsum() - 1, 24))
        self.prior = tensor(np.log(prior).astype("f"))

    def forward(self, z, i):
        n, b = i.shape
        x = ((z["x"][i] - z["mean"]) * z["scale"]).clamp(-5, 5)
        ctx = ((z["ctx"][i] - z["mu"]) * z["std"]).clamp(-5, 5)
        live = z["live"][i]
        v = F.silu(x.reshape(n, b * 10, -1) @ self.enc + self.b)
        v = F.dropout(v, p=0.14, training=self.training)
        a = F.silu(v @ self.act).reshape(n, b, 10, 24) * live[..., None]
        team = a.reshape(n, b, 2, 5, 24).sum(3).reshape(n, b, 48)
        team = torch.cat([team * 0.45, (a * z["carry"][i, ..., None]).sum(2)], 2)
        u = a.reshape(n, b * 10, 24) @ self.aux
        if not self.solo:
            u = (u.reshape(n, b, 10, 16) + (team @ self.msg)[:, :, None]).reshape(n, b * 10, 16)
        actor = (F.silu(u) @ self.local).reshape(n, b, 10, 8) + self.local0
        state = torch.cat([team, ctx], 2)
        g = F.dropout(F.silu(state @ self.core + self.c), p=0.20, training=self.training)
        out = g @ self.out + self.d
        left = z["left"][i]
        fight = out[:, :, :5] + self.fight0
        site = out[:, :, 5:12] + self.site0
        site = site.masked_fill((left <= 5)[..., None] & self.site_open, -1e4)
        site = site[:, :, None, :] + self.fs[:, None]
        direct = out[:, :, 12:18] + self.value0
        tail = out[:, :, 18:24] + self.value0
        block = (left <= 15)[..., None] & self.play
        direct = direct.masked_fill(block, -1e4)
        tail = tail.masked_fill(block, -1e4)
        if not self.coarse:
            detail = F.pad(out[:, :, 24:], (0, 1))[:, :, self.index]
            fight = (fight[:, :, self.group] + detail + self.prior).masked_fill(~z["possible"][i], -1e4)
            site = site[:, :, self.group]
            if self.full:
                site = site + self.branch_site[:, None]
        return actor, fight, site, direct, tail

    def price(self):
        if self.coarse:
            return self.fy
        shared = self.fy[:, self.group]
        return shared + self.branch_pay if self.full else shared

    def train_loss(self, z, y, i, row, col, pure):
        a, f, s, d, v = self(z, i)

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
            aux = (base * z["live"][i]).sum(2)
            main = main + ce(f, j) * 0.55 + seen * (follow + 0.20 * aux)
        return (main * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        a, f, s, d, v = self(z, i)
        cond = (v[:, :, None, None] + self.price()[:, None, :, None] + self.sy[:, None, None]).masked_fill(
            ~self.allowed, -1e4
        )
        q = f.softmax(-1)
        joint = q[..., None] * s.softmax(-1)
        chain = (joint[..., None] * cond.softmax(-1)).sum(2)
        return dict(
            actor=a.sigmoid() * z["live"][i, ..., None],
            site=joint.sum(2),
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
    net = Sequence(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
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
            if key != "pure" or k == "direct"
        }


def run(z, a, split, key):
    start = time.monotonic()
    prep = setup(design(z, a, key), key, split)
    prep[2]["possible"] = tensor(a["possible"])
    if key != "coarse":
        prep[3]["fight"] = tensor(z["code"])
    mask = prep[1].any(0)
    runs = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        if k != "actor":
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
    z, a = inputs()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            run(z, a, split, key)
