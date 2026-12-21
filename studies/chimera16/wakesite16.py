"""Which members of a lineup can hold site pressure five seconds later?

Supplement the 29 fight outcomes and seven team site states with a
mutually exclusive distribution for each living player at five seconds.
States are dead by five seconds, alive after a plant or round end,
alive outside both sites, at the frozen focus or at the other site.
Death takes precedence. Use raw route distance <= 650 at +5, with
focus taking precedence on overlaps. Mask the four unavailable
continuing poses. No later pose is a feature. All panels are development.

Smooth swaps the raw pressure inputs for a filtered route. Fate adds
the five-class supervision and readout also feeds the expected counts
and the carrier distribution into team logits. Detached stops gradients
across that link. Pure uses the same readout with terminal loss only.
Heavy increases supervision. Raw, open and alternate replace filtered
distance with original, spatially filtered and undirected routes.
Stale uses changes one second earlier. Rotate cycles access between
surviving players on the same team. Other inputs are fixed.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import Sequence, design
from torch.nn import functional as F
from wakenet16 import access, features
from wakenet16 import inputs as source

MAIN = ("smooth", "fate", "readout", "open")
TEST = ("raw", "alternate", "stale", "rotate", "detached", "pure", "heavy")


def path(split, key):
    return OUT / f"wakesite-{split}-{key}-local.npz"


def labels(z, b):
    d = development()[0]
    r = z["r"]
    n = len(r)
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    nxt = np.minimum(r + 1, len(d) - 1)
    tick = d.seconds.to_numpy()
    ok = (group[nxt] == group[r]) & (tick[nxt] - tick[r] == 5)
    cont = z["site"] < 4
    np.testing.assert_array_equal(z["known"], ok | ~cont)
    future = np.zeros((n, 10), int)
    future[z["live"]] = 1
    k = np.flatnonzero(ok & cont)
    j = np.searchsorted(r, nxt[k])
    np.testing.assert_array_equal(r[j], nxt[k])
    arms = b["raw"][j, :, -1]
    focus = arms[np.arange(len(k)), z["focus"][k]]
    away = arms[np.arange(len(k)), 1 - z["focus"][k]]
    live = z["live"][j]
    near = (focus <= 650) & live
    np.testing.assert_array_equal(near, z["aux"][k, :, 0])
    future[k] = np.where(near, 3, np.where(away <= 650, 4, 2)) * live
    lost = z["aux"][:, :, 1].astype(bool)
    future[lost] = 0
    assert (future[~z["live"]] == 0).all()
    assert ((future == 0) & z["live"] & ~lost).sum() == 0
    return future


def inputs():
    z, a, b = source()
    a["fate"] = labels(z, b)
    with np.load(OUT / "wakeroute-local.npz") as f:
        for k in ("r", "live"):
            np.testing.assert_array_equal(z[k], f[k])
        for k in ("dist", "open", "alt"):
            b[k] = access(z, f[k])
        b["lag"] = access(z, f["dist"], 2)
    return z, a, b


class Forecast(Sequence):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, key)
        self.key = key
        # Preserve initial predictions and dropout RNG against the control.
        self.fate = torch.nn.Parameter(torch.zeros(n, 16, 5, device=DEVICE))
        self.change = torch.nn.Parameter(torch.zeros(n, 15, 48, device=DEVICE))
        self.register_buffer("offset", tensor([-3.0, -2.2, 0.0, -1.9, -2.3]))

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
        # Discount pressure by the surviving access probabilities at each site.
        fate = (F.silu(u) @ self.fate).reshape(n, b, 10, 5) + self.offset
        if self.key in ("readout", "detached", "pure"):
            expected = fate.softmax(-1) * live[..., None]
            if self.key == "detached":
                expected = expected.detach()
            by_side = expected.reshape(n, b, 2, 5, 5).sum(3).reshape(n, b, 10)
            holder = (expected * z["carry"][i, ..., None]).sum(2)
            out = out + torch.cat([by_side, holder], 2) @ self.change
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
        return actor, fight, site, direct, tail, fate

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
            if self.key != "smooth":
                base = base + (1.25 if self.key == "heavy" else 0.5) * ce(fate, y["fate"][i])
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
        return dict(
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
    if key != "coarse":
        prep[3]["fight"] = tensor(z["code"])
    mask = prep[1].any(0)
    runs = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.stack([u[k] for u in runs]).mean(0) for k in runs[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        if k == "fate":
            np.testing.assert_allclose(v.sum(2), z["live"][mask], atol=1e-6)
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
            src = {"raw": "site", "open": "open", "alternate": "alt", "stale": "lag"}.get(key, "dist")
            v = features(z, dict(b, site=b[src]), "rotate" if key == "rotate" else "joint")
            run(v, a, split, key)
