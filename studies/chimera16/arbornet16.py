"""Forecast competing responses of teammates at a common pause.

Pool eligible helpers with shared player weights. Forecast the first
qualifying shooter and timing in 17 cells. Condition the nine reply
states on time, reply type and whether the responder also fired first.
Predict any helper death and eventual win in each of 153 branches.
Outputs marginalize before scoring. Separate direct heads forecast
counter and trade assignments, personal outcomes and team results.

Joint trains all losses. Solo blocks messages to player heads, keeping
the competition normalizer, and drops explicit shared geometry.
Mute blocks those messages while keeping all the geometry. Average
normalizes the team representation by the eligible count. Simple
combines averaging and Mute with direct losses only.
 Direct drops the conditional chain. Flat
removes same-player links, untimed removes time in the link. Rotate
reassigns the extra estimated visible geometry among eligible helpers,
preserving total evidence. Present omits tracking and shared geometry,
now additionally omits the prior sight flag. Plain omits all added
geometry. No_fire drops recent friendly fire features. Round weights
training rounds equally. Focus upweights possible-contact rows.
Development only. No actual intermediate outcomes are deployment inputs.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from arborgrid16 import FILE
from torch import nn
from torch.nn import functional as F
from zephyrnet16 import DEVICE, OUT, SEEDS, SPLITS, columns, create, tensor

SIZE = 128
STEPS = 230
MORE = ("mute", "average", "simple")
MAIN = ("joint", "solo", "direct")
TEST = ("flat", "untimed", "rotate", "present", "now", "plain", "no_fire", "round", "focus", "winner")


def path(s, k):
    return OUT / f"arbornet-{s}-{k}-local.npz"


def inputs():
    z = create()
    with np.load(FILE) as f:
        g = dict(f)
    valid = g["valid"]
    idx = g["idx"]
    assert np.array_equal(np.sort(idx[valid]), np.arange(len(z["r"])))
    src = idx.clip(min=0)
    np.testing.assert_array_equal(g["r"][:, None] * valid, z["r"][src] * valid)
    peer = np.arange(len(z["r"]))
    change = (np.arange(4)[None] + 1) % g["qty"][:, None]
    peer[idx[valid]] = idx[np.arange(len(idx))[:, None], change][valid]
    np.testing.assert_array_equal(z["e"][peer], z["e"])
    np.testing.assert_array_equal(z["age"][peer], z["age"])
    z["peer"] = peer
    return z, g


def features(z, key):
    x = columns(z, key)
    if key == "rotate":
        x[:, -50:] = x[z["peer"], -50:]
    return x


def links(key):
    j = np.arange(17)[:, None]
    k = np.arange(9)[None]
    same = (j // 4 == k % 4) & (j < 16) & (k < 8)
    when = np.where(j == 16, 4, j % 4)
    if key == "untimed":
        when = np.where(j == 16, 4, 0)
    return when * 6 + (k // 4) * 2 + same * (key != "flat")


class Team(nn.Module):
    def __init__(self, n, w, key):
        super().__init__()

        def matrix(a, b, g=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (g / a**0.5))

        def bias(*dims):
            return nn.Parameter(torch.zeros(n, *dims, device=DEVICE))

        self.key = key
        self.a = matrix(w, 48)
        self.b = bias(1, 48)
        self.own = matrix(48, 32)
        self.msg = matrix(48, 32)
        self.local = matrix(32, 16, 0.30)
        self.c = bias(1, 16)
        self.glob = matrix(48, 16, 0.25)
        self.d = bias(1, 16)
        self.extra = bias(30)
        self.value = bias(30, 4)
        self.register_buffer("link", tensor(links(key)))
        self.register_buffer("same", tensor(links("joint") % 2 == 1))
        self.register_buffer(
            "prior",
            tensor([-4.0, -3.0, -3.0, -2.7, -3.7, -3.9, -3.5, -4.0, -1.9, -3.2, -3.1, -3.8, -4.3, 0.0, 0.0, 0.0]),
        )
        self.register_buffer("prior_end", tensor([0.0, 0.0, -2.0, -2.4]))

    def forward(self, z, i):
        n, b = i.shape
        valid = z["valid"][i]
        raw = z["x"][z["idx"][i]]
        x = ((raw - z["mean"]) * z["scale"]).clamp(-6, 6)
        h = F.dropout(F.silu(x.reshape(n, b * 4, -1) @ self.a + self.b), p=0.18, training=self.training)
        h = h.reshape(n, b, 4, -1) * valid[..., None]
        team = h.sum(2) * 0.5
        part = (h.reshape(n, b * 4, -1) @ self.own).reshape(n, b, 4, -1)
        if self.key in ("average", "simple"):
            team = h.sum(2) / valid.sum(2, keepdim=True)
        if self.key not in ("solo", "mute", "simple"):
            part = part + (team @ self.msg)[:, :, None]
        u = F.dropout(F.silu(part), p=0.18, training=self.training)
        v = (u.reshape(n, b * 4, -1) @ self.local + self.c).reshape(n, b, 4, 16) + self.prior
        out = team @ self.glob + self.d
        local = v.masked_fill(~valid[..., None], -1e4)
        shot = torch.cat([local[..., :4].reshape(n, b, 16), out[:, :, :1]], -1)
        reply = torch.cat([local[..., 4:6].transpose(2, 3).reshape(n, b, 8), out[:, :, 1:2]], -1)
        person = torch.cat([local[..., 6:8].transpose(2, 3), out[:, :, 2:4, None]], -1)
        end = out[:, :, 4:8] + self.prior_end
        tail = out[:, :, 8:12] + self.prior_end
        return shot, reply, person, end, tail, v[..., 8:13]

    def loss(self, z, i, row):
        f, r, a, e, t, v = self(z, i)

        def ce(p, y):
            return -F.log_softmax(p, -1).gather(-1, y[..., None]).squeeze(-1)

        end = z["end"][i]
        cost = ce(e, end)
        if self.key != "winner":
            j = z["shot"][i]
            k = z["reply"][i]
            valid = z["valid"][i]
            binary = F.binary_cross_entropy_with_logits(v, z["personal"][i], reduction="none")
            cost = cost + ce(f, j) + ce(a, z["person"][i]).sum(2) + 0.18 * (binary.sum(-1) * valid).sum(-1)
            if self.key not in ("direct", "simple"):
                nxt = r + self.extra[row[:, :, None], self.link[j]]
                last = t + self.value[row, self.link[j, k]]
                cost = cost + ce(nxt, k) + ce(last, end)
        return (cost * z["w"][i]).mean(1).sum()

    def predict(self, z, i):
        f, r, a, e, t, v = self(z, i)
        out = dict(head=e.softmax(-1))
        if self.key == "winner":
            return out
        out.update(shot=f.softmax(-1), person=a.softmax(-1), personal=v.sigmoid() * z["valid"][i, ..., None])
        if self.key not in ("direct", "simple"):
            rep = out["shot"][..., None] * (r[:, :, None] + self.extra[:, None, self.link]).softmax(-1)
            law = rep[..., None] * (t[:, :, None, None] + self.value[:, None, self.link]).softmax(-1)
            out.update(
                reply=rep.sum(2),
                end=law.sum((2, 3)),
                trade_live=law[:, :, :, 4:8, :2].sum((2, 3, 4)),
                trade_win=law[:, :, :, 4:8, 1::2].sum((2, 3, 4)),
                same=(rep * self.same).sum((2, 3)),
            )
        return out


def prepare(z, g, s):
    tr = z[s + "_train"]
    train = tr[:, g["demo"]]
    test = z[s + "_test"][:, g["demo"]]
    n = len(tr)
    batches = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        batches.append(tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in train], 1)))
    m = test.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in test]))
    valid = tensor(np.arange(m)[None, :] < test.sum(1)[:, None])
    order = tensor(np.argsort(np.where(test)[1]))
    x = np.concatenate([z["x"], z["angle"]], 1)
    blocks = [x[z["demo"] == i] for i in range(tr.shape[1])]
    avg = tr.astype(float) / (tr @ np.array([len(x) for x in blocks]))[:, None]
    mean = avg @ np.stack([v.sum(0, dtype=float) for v in blocks])
    sq = avg @ np.stack([np.square(v).sum(0, dtype=float) for v in blocks])
    data = {k: tensor(g[k]) for k in ("shot", "reply", "end", "valid")}
    data.update(
        mean=mean.astype("f"),
        scale=tensor(((sq - mean**2).clip(min=0.16**2) ** -0.5).astype("f"))[:, None, None],
        idx=tensor(g["idx"].clip(min=0)),
        person=tensor(np.c_[g["counter"], g["trade"]]),
        personal=tensor(np.stack([g[k] for k in ("fire", "direct", "death", "kill", "cover")], -1).astype("f")),
    )
    return n, batches, held, valid, order, np.flatnonzero(test.any(0)), data


def run(z, g, s, key, prep):
    start = time.monotonic()
    n, batches, held, mask, order, ids, data = prep
    x = features(z, key)
    w = np.ones(len(g["r"]))
    if key == "focus":
        w[g["seen"].any(1)] = 4
    if key == "round":
        w = 1 / np.bincount(g["group"])[g["group"]]
    mu = data["mean"] * np.any(x != 0, axis=0)
    u = dict(data, x=tensor(x), w=tensor((w / w.mean()).astype("f")), mean=tensor(mu)[:, None, None])
    row = tensor(np.arange(n))[:, None]
    output = {}
    for seed, batch in zip(SEEDS, batches, strict=True):
        torch.manual_seed(seed)
        net = Team(n, x.shape[1], key)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.09, fused=True)
        for i in batch.unbind(0):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(u, i, row)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            parts = [net.predict(u, j) for j in held.split(256, 1)]
            for k in parts[0]:
                p = torch.cat([part[k] for part in parts], 1)[mask][order].cpu().numpy()
                output[k] = output.get(k, 0) + p / len(SEEDS)
    for k, v in output.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k in ("head", "shot", "person", "reply", "end"):
            np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
    if key != "winner":
        invalid = ~g["valid"][ids]
        assert not output["shot"][:, :16].reshape(len(ids), 4, 4)[invalid].any()
        assert not output["person"][:, :, :4].transpose(0, 2, 1)[invalid].any()
    if key not in ("winner", "direct", "simple"):
        assert not output["reply"][:, :8].reshape(len(ids), 2, 4).transpose(0, 2, 1)[invalid].any()
    np.savez(path(s, key), idx=ids, **output)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST + MORE)
    parser.add_argument("--additional", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, g = inputs()
    for s in [args.split] if args.split else SPLITS:
        prep = prepare(z, g, s)
        for key in (
            [args.model] if args.model else MORE if args.additional else MAIN + MORE + (TEST if s == "strict" else ())
        ):
            run(z, g, s, key, prep)


if __name__ == "__main__":
    main()
