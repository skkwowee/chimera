"""Predict first exposure, the ensuing fight and the round after an ally death.

One GPU model per held series and map on the Beech helper population.
Predict first personal shot vs taking gun damage (ties count as firing)
within 32 ticks, later or neither. Predict six endings separately for
each onset and the round result given the ending. Integrate at inference
over ALL those possibilities. Direct learns the same labels in parallel
with no conditioning. Winner fits only the win loss. No outcomes in
inputs. Player telemetry, public casualty counts and estimated cues from
Cedar. Enemy positions absent except possible friendly observations.
The helper side is the forecast perspective. Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from beechview16 import sample
from estuarynet16 import DEVICE, SEEDS, tensor
from exactbridge16 import partners
from history16 import OUT
from torch import nn
from torch.nn import functional as F

SPLITS = ("strict", "teams", "maps")
MAIN = ("tree", "direct", "winner")
TEST = (
    "kit",
    "team",
    "silent",
    "wrong",
    "latest",
    "stale",
    "motion",
    "lag",
    "mirror",
    "static",
    "no_aim",
    "no_time",
    "no_role",
)
ARC = ("context", "raw", "value")
PROBES = ("far", "roster", "corridor", "context_silent", "context_wrong", "context_lag")
STEPS = 240
BATCH = 128


def path(split, key):
    return OUT / f"aldernet-{split}-{key}-local.npz"


def labels(t):
    a, b = t["fire"], t["incoming"]
    first = np.minimum(a, b)
    assert (a <= t["outgoing"]).all()
    start = np.where(first == 999, 0, 1 + (b < a) + 2 * (first > 32))
    link = np.minimum(t["answer"], t["from_killer"]) < 999
    assert np.all(link[t["trade"]])
    end = np.where(t["trade"], 4 + t["dead"], np.where(link, 2 + t["dead"], t["contact"].astype(int)))
    assert not end[start == 0].any()
    assert not (end[np.isin(start, [2, 4])] == 0).any()
    return start, end, t["won"].astype(int)


def features(a, t, m, f, h, key):
    j = np.arange(len(a))
    peer = np.where(np.roll(a, -1) == a, j + 1, np.searchsorted(a, a))
    steps = h.astype(float)
    pooled = np.stack([np.bincount(a, weights=s)[a] for s in steps.reshape(len(a), -1).T], 1)
    # Replace equal-width blocks to match random initialization and dropout masks.
    raw = m[:, f["forward"]].copy()
    if key in ("motion", "lag", "mirror"):
        if key == "motion":
            raw[:, len(f["team"]) :] = m[peer][:, f["forward"][len(f["team"]) :]]
        elif key == "lag":
            raw = np.c_[m[:, f["stale"]], m[:, f["lag"][len(f["move"]) :]]]
        else:
            raw = m[:, f["reverse"]]
    if key == "static":
        raw[:, len(f["team"]) :] = 0
    if key == "kit":
        raw[:, len(f["kit"]) :] = 0
    if key == "no_aim":
        raw[:, len(f["marker"]) : len(f["team"])] = 0
        raw[:, len(f["move"]) :] = 0
    if key == "wrong":
        steps = steps[peer]
    if key in ("silent", "kit"):
        pooled *= 0
    if key in ("team", "silent", "kit"):
        steps *= 0
    if key in ("latest", "stale"):
        steps = steps[:, :, [0 if key == "latest" else 2]].repeat(3, 2)
    out = np.c_[raw, pooled, steps.reshape(len(a), -1)]
    return np.pad(out, ((0, 0), (0, (-out.shape[1]) % 8))).astype("f")


def folds(d, r, s):
    if s == "maps":
        m = d["map"].to_numpy()[r]
        pairs = [(m != v, m == v) for v in np.unique(m)]
    else:
        pairs = list(partners(d, r, 0, "both", s == "strict"))
    tr, te = map(np.stack, zip(*pairs, strict=True))
    assert (te.sum(0) == 1).all() and not (tr & te).any()
    return tr, te


class Response(nn.Module):
    def __init__(self, n, w, key):
        super().__init__()

        def param(i, j, scale):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (scale / i**0.5))

        self.a = param(w, 64, 1.2)
        self.b = param(64, 32, 1.1)
        self.c = param(32, 48, 0.25)
        self.offset = nn.Parameter(torch.zeros(n, 1, 64, device=DEVICE))
        self.bias = nn.Parameter(torch.zeros(n, 1, 48, device=DEVICE))
        self.key = key
        self.conditional = key not in ("direct", "winner")
        self.start = tensor([0.9, -1.0, -1.5, -0.5, -1.3])
        self.end = tensor([0.0, -0.5, -1.0, -1.0, -0.7, -2.6])
        self.mask = tensor([[0.0] + [-1e4] * 5, [0.0] * 6, [-1e4] + [0.0] * 5, [0.0] * 6, [-1e4] + [0.0] * 5])

    def forward(self, x):
        a = F.dropout(F.silu(x @ self.a + self.offset), 0.25, self.training)
        h = F.silu(a @ self.b) @ self.c + self.bias
        first = h[..., :5] + self.start
        base = h[..., 5:11] + self.end
        win = h[..., 11:12]
        if not self.conditional:
            return first, base, win
        shift = h[..., 12:42].unflatten(-1, (5, 6))
        if self.key == "no_time":
            shift = shift[..., [0, 1, 2, 1, 2], :]
        if self.key == "no_role":
            shift = shift[..., [0, 1, 1, 3, 3], :]
        branch = base.unsqueeze(-2) + shift + self.mask
        return first, branch, win + h[..., 42:48]


def fit(x, targets, split, key, seed):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    train = tensor(tr.astype("f"))
    weights = train / train.sum(1, keepdim=True)
    mu = (weights @ x).unsqueeze(1)
    scale = ((weights @ x.square()).unsqueeze(1) - mu.square()).clamp_min(0.01).rsqrt()
    model = Response(n, x.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.15, fused=True)

    def run(idx):
        return model(((x[idx] - mu) * scale).clamp(-4, 4))

    for idx in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        onset, end, win = run(idx)
        a, b, y = targets[idx].unbind(-1)
        if model.conditional:
            end = end.gather(2, a[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
            win = win.gather(2, b[..., None])
        loss = F.binary_cross_entropy_with_logits(win.squeeze(2), y.float(), reduction="none")
        if key != "winner":
            loss = (
                loss
                - F.log_softmax(onset, -1).gather(2, a[..., None]).squeeze(2)
                - F.log_softmax(end, -1).gather(2, b[..., None]).squeeze(2)
            )
        loss.mean(1).sum().backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
        keep = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        parts = []
        for idx in held.split(512, 1):
            onset, end, win = run(idx)
            p = onset.softmax(-1)
            q = end.softmax(-1)
            if model.conditional:
                q = (p[..., None] * q).sum(2)
                v = (q * win.sigmoid()).sum(2, keepdim=True)
            else:
                v = win.sigmoid()
            parts.append(torch.cat([p, q, v], 2))
        return torch.cat(parts, 1)[keep][tensor(np.argsort(np.where(te)[1]))]


def extension(d, a, t):
    """Static rays to possible lanes and public timing of casualties.

    Origin of each probe is a friendly observation. Sight rays from
    the victim's last living pose and from a helper extrapolated at
    constant speed are estimates. Movement may be blocked. Positions
    of opponents outside past estimated friendly vision are unused.
    """
    from cedarview16 import events
    from cedarviewlink16 import paths
    from refugegrid16 import read

    z = read()
    _, fall, _, _ = events(d, z)
    clock = t["clock"]
    sec = (clock - z["start"][t["e"]]) / 64
    delta = (clock[:, None] - fall[t["r"]]) / 64
    own = np.arange(10)[None, :] // 5 == t["i"][:, None] // 5
    recent = np.where(delta >= 0, np.exp(-np.maximum(0, delta) / 4), 0.0)
    assert ((own & (delta < 0)).sum(1) == t["allies"]).all()
    assert ((~own & (delta < 0)).sum(1) == t["foes"]).all()
    sides = np.c_[sec / 90, sec > 60, sec > 85, (recent * own).sum(1), (recent * ~own).sum(1)]
    xx = z["x"][t["e"], z["off"].searchsorted(t["age"])]
    living = own & (delta < 0)
    armor = (xx[:, :, 6] * living).sum(1) / 100
    gun = ((xx[:, :, 7] > 3000) * living).sum(1)
    full = (xx[:, :, 5] == 100) & living
    life = np.c_[armor, gun, full.sum(1)]
    lanes, err = paths(d, t, a)

    def probe(k):
        rows = lanes[:, k, :9]
        return np.c_[rows.mean(1), rows.any(1), (rows * np.exp(-err[:, :9] / 14)).max(1)]

    return sides, life, np.c_[probe(0), probe(1), probe(2)], np.c_[probe(0), probe(7), probe(8)]


def augment(x, extra, key):
    sides, life, arc, wrong = extra
    if key == "far":
        arc = wrong
    if key == "roster":
        arc = arc * 0
    if key == "corridor":
        sides, life = sides * 0, life * 0
    v = np.c_[x, sides, life, arc]
    return np.pad(v, ((0, 0), (0, (-v.shape[1]) % 8))).astype("f")


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--extension", action="store_true")
    args = p.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    d, a, t, m, f, h, _, _ = sample()
    y = tensor(np.column_stack(labels(t)))
    extra = extension(d, a, t)
    for s in SPLITS:
        split = folds(d, t["r"], s)
        print(s, len(split[0]), flush=True)
        base = () if args.extension else MAIN + (TEST if s == "strict" else ())
        for key in base + ARC + (PROBES if s == "strict" else ()):
            start = time.monotonic()
            v = features(a, t, m, f, h, key.removeprefix("context_"))
            if key not in base:
                v = augment(v, extra, key)
            x = tensor(v)
            kind = {"raw": "direct", "value": "winner"}.get(key, key)
            pred = torch.stack([fit(x, y, split, kind, k) for k in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :5].sum(1), 1.0, atol=1e-6)
            np.testing.assert_allclose(pred[:, 5:11].sum(1), 1.0, atol=1e-6)
            np.savez(path(s, key), r=t["r"], i=t["i"], e=t["e"], pred=pred if kind != "winner" else pred[:, 11:])
            print(s, key, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
