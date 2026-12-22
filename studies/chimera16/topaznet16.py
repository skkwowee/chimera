"""Topaz. Name two ordered gun kills before a potential equalizer.

Start at all active opposing gun kills and reuse Sapphire's two
margin changes. For two named pairs both decisive ticks must be
single opposing gun deaths, with a positive delay. Include the
possibility of an unnamed reply within each outcome. Pressure
predicts timing, the first pair and response type. For each possible
first pair and response, score all compatible live second pairs,
excluding the first victim from both roles. Marginalize times before
choosing names. Link learns an interaction between the two matchups.
Separate omits the interaction. All controls share the same masks.
The primary strict comparison is summed Brier over the 625 ordered
pairs of pairs that lose a one-player lead and recover it, plus null.
No conditioning on a future event at evaluation. Development only.
"""

import time

import numpy as np
import torch
from dahliabank16 import K, V
from rubybank16 import BANK
from rubynet16 import DEVICE, OUT, SEEDS, SPLITS, fit, load, make, task, tensor
from sapphirenet16 import targets as history
from sapphirespan16 import Span
from torch import nn
from torch.nn import functional as F

MAIN = ("link", "separate")
TEST = ("quiet", "peer", "teamcue", "delayed", "still", "wrong", "lane", "static")


def path(s, key):
    return OUT / f"topaznet-{s}-{key}-local.npz"


def targets(z):
    t = history(z)
    n = len(z["i"])
    second = np.full(n, 50)
    first = np.where(t["source"] < 10, t["victim"] * 5 + t["source"] % 5, 50)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    lo, hi = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero((first < 50) & (t["reply"] < 449) & (t["reply"] > t["lag"])):
        group = e[lo[j] : hi[j]]
        hit = group[group[:, 1] == z["tick"][j] + t["reply"][j]]
        if len(hit) != 1:
            continue
        _, _, a, v, gun, _, _ = hit[0]
        if gun and a >= 0 and a // 5 != v // 5:
            assert t["victim"][j] not in (a, v) and z["live"][j, a] and z["live"][j, v]
            second[j] = 5 * v + a % 5
            assert relation()[first[j], second[j]] == t["end"][j]
    named = second < 50
    t.update(one=first, two=second, named=named)
    t["code"] = np.column_stack((t["code"], first, second, t["end"]))
    print("named", np.bincount(t["end"][named]), "ahead", np.bincount(t["end"][t["ahead"] & named]), flush=True)
    return t


def relation():
    same = V[:, None] // 5 == V // 5
    legal = (V[:, None] != V) & (V[:, None] != K)
    return np.where(legal, np.where(same, 3, np.where(K[:, None] == V, 1, 2)), 0)


def inputs(z, key):
    a, e, *rest = make(z, key)
    if "rays" not in z:
        with np.load(BANK) as f:
            np.testing.assert_array_equal(z["kills"], f["kills"])
            z["rays"] = f["edges"]
    q = z["rays"][:, :, ([0] * 5 if key == "static" else [0, 1, 2, 3, 4])]
    rays = np.concatenate([q, q[:, K * 5 + V % 5]], -1).reshape(len(q), 50, -1)
    return a, torch.cat([e, tensor(rays)], -1), *rest


class Ordered(Span):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.pairing = nn.Parameter(torch.randn(n, 32, 18, device=DEVICE) * 0.06)
        self.valid = tensor(relation()).view(1, 1, 50, 50)
        self.repeat = tensor((K[:, None] == K).astype("f"))

    def event(self, h, a, live, op):
        law = super().event(h, a, live, op)
        n, m = live.shape[:2]
        y = (h @ self.pairing).reshape(n, m, 50, 18)
        b = y[..., 0].unsqueeze(-2) + y[..., 1].unsqueeze(-1) + 0.75 * self.repeat
        interaction = y[..., 2:10] @ y[..., 10:].transpose(-1, -2)
        logits = (b + 0.5 * interaction * (self.key != "separate")).masked_fill(~op.unsqueeze(-2), -1.0e4)
        return law, logits

    def loss(self, out, y, actor, hit, live, op):
        law, logits = out[0]
        loss = super().loss((law, *out[1:]), y, actor, hit[..., :1], live, op)
        _, first, second, end = hit.unbind(-1)
        m = first.clamp_max(49)[..., None, None].expand(-1, -1, 1, 50)
        q = logits.gather(-2, m).squeeze(-2)
        mask = self.valid.expand_as(logits).gather(-2, m).squeeze(-2) == end[..., None]
        lp = F.pad(q.masked_fill(~mask, -1.0e4), (0, 1)).log_softmax(-1)
        ce = -lp.gather(-1, second[..., None]).squeeze(-1)
        use = (first < 50) & (end > 0)
        return loss + 2.5 * (ce * use).mean(1).sum()

    def predict(self, out, offset, live, op):
        law, logits = out[0]
        prior = law.exp().flatten(2)
        groups = prior[:, :, :720].view(*live.shape[:2], 3, 10, 6, 4)[:, :, :, :, :5].sum(2).flatten(2, 3)
        names = 0.0
        for code in (1, 2, 3):
            q = F.pad(logits.masked_fill(self.valid != code, -1.0e4), (0, 1)).softmax(-1)[..., :50]
            names = names + groups[..., code, None] * q
        return torch.cat([prior, out[-1].sigmoid()[..., None], names.flatten(2)], -1)


def run(models, tests, dest, model, build=inputs, make_task=task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 3222) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :721].reshape(-1, 1, 721)
            np.testing.assert_allclose(p.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :720].reshape(-1, 3, 2, 5, 6, 4).sum((1, 5))
            live = z["live"][i].reshape(-1, 2, 5)
            assert not edges[~live].any()
            assert not (edges[:, :, :, :5] * ~live[:, ::-1, None, :]).any()
            pair = pred[:, 722:].reshape(-1, 50, 50)
            assert not pair[:, relation() == 0].any()
            lim = p[:, :, :720].reshape(-1, 3, 10, 6, 4)[:, :, :, :5].sum((1, 4)).reshape(-1, 50)
            assert (pair.sum(2) <= lim + 1.0e-6).all()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred[:, :722], pair=pair)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Ordered)
