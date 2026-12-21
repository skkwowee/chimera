"""Pecan. Predict first-second activity and subsequent danger together.

Strict primary is per-pause mean living-slot Brier of no personal shot,
gun HP or death through +1s followed by death by +5s. Sequence multiplies
the predicted quiet gate by conditional death. Compare against direct
binary and reverse factorization (any delayed death times quiet given
that death) within the same fold, seed, network and minibatches. Predict
the six damage/survival classes conditional on each nonfatal phase. Also
train trade, kill, survival and round heads. No future at inference.
Aux ablates the tactical heads. Controls are changes to specific
input blocks only. Blank removes site access and the Umber/Vale probes,
shift rotates those blocks among living allies, solo removes team sums.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK, K, V
from kauribank16 import FILE as KAURI
from kauribank16 import REV
from nyssabank16 import FILE as NYSSA
from nyssanet16 import design
from pecanbank16 import FILE as PECAN
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("full", "blank")
TEST = (
    "solo",
    "shift",
    "no_angle",
    "no_site",
    "aux",
    "static",
    "reverse",
    "wrong",
    "team",
    "silent",
    "gun",
    "step",
    "old",
    "no_view",
)
STEPS = 140
BATCH = 48


def path(s, key):
    return OUT / f"pecannet-{s}-{key}-local.npz"


DETAILS = (
    "duplicate",
    "plain",
    "screen",
    "ready",
    "moving",
    "buddy",
    "stale_help",
    "lagged",
    "reverse_push",
    "open",
    "press",
    "apart",
)


def detail(t, b, key):
    """Exploratory probes after the large no_angle cost.

    Plain starts with unfiltered opportunity fractions only. Screen
    uses smoke filtering. Ready adds proximity and both ready aims.
    Moving adds positive approach. Buddy and stale_help keep those
    inputs but rotate or delay allies' readiness and aim. Lagged and
    reverse_push alter positive approach only. Open keeps the area,
    proximity and advance but omits all ready aim. Press uses two
    aim-by-motion terms instead of the first two fractions. Apart
    cycles the opponent for each opener while preserving each opener's
    distribution over living opponents. Duplicate must reproduce Full.
    """
    a = b["angle"].copy()
    if key in ("plain", "screen", "ready", "moving", "open"):
        a[..., 8:] = 0
        if key in ("plain", "screen"):
            a[..., 3:] = 0
        if key == "ready":
            a[..., 7] = 0
        if key == "open":
            a[..., 4:7] = 0
    if key in ("buddy", "stale_help"):
        with np.load(OUT / "valeline-local.npz") as f:
            np.testing.assert_array_equal(f["r"], b["r"])
            a[..., 8:] = f["wrong" if key == "buddy" else "lag"][:, :, [1, 2, 3, 6, 10, 11, 12, 13]]
    if key in ("plain", "lagged", "reverse_push", "press"):
        with np.load(OUT / "umberline-local.npz") as f:
            np.testing.assert_array_equal(f["r"], b["r"])
            u = f["probe"]
        if key == "plain":
            a[..., :3] = u[..., :3]
        if key == "lagged":
            a[..., 7] = u[..., 14]
        if key == "reverse_push":
            a[..., 7] = u[..., 13]
        if key == "press":
            a[..., :2] = u[..., 15:17]
    if key == "apart":
        a = a[np.arange(len(a))[:, None], 5 * V + t["peer"][:, K] % 5]
    return a


def inputs(t, g, h, b, key):
    x, e = design(t, g, h, key)
    site, angle = b["site"], b["angle"]
    if key in DETAILS:
        angle = detail(t, b, key)
    if key == "shift":
        ids = np.arange(len(x))[:, None]
        peer = t["peer"]
        site = site[ids, peer]
        angle = angle[ids, 5 * peer[:, V] + peer[:, K] % 5]
    if key in ("no_angle", "blank"):
        angle = angle * 0
    if key in ("no_site", "blank"):
        site = site * 0
    return torch.cat([x, tensor(site)], -1), torch.cat([e, tensor(angle), tensor(angle[:, REV])], -1)


class Player(nn.Module):
    def __init__(self, n, key):
        super().__init__()

        def w(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / i**0.5)

        self.key = key
        self.edge = w(128, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.actor = w(120, 48)
        self.local = w(48, 48)
        self.team = w(48, 48, 0.33)
        self.readout = w(48, 32, 0.35)
        self.base = nn.Parameter(
            tensor(
                [0.0, -3.4, -3.7, -4.7]
                + [0.0, -3.3, -4.0, -6.0, -4.0, -3.6]
                + [0.0, -1.5, -2.3, -5.0, -2.0, -1.2] * 2
                + [-3.5, -3.2, 1.25, -4.0, -3.0, -2.6, -3.8, -3.8, -3.8, 0.0]
            ).repeat(n, 1, 1)
        )

    def forward(self, x, e, live, opp):
        n, m = x.shape[:2]
        u = F.silu(e.flatten(1, 2) @ self.edge + self.bias).view(n, m, 10, 5, 32)
        message = u.masked_fill(~opp[..., None], -1.0e4).amax(3) * live[..., None]
        a = F.dropout(
            F.silu(torch.cat([x, message], -1).flatten(1, 2) @ self.actor), 0.18, self.training
        ) * live.reshape(n, m * 10, 1)
        team = (a.view(n, m * 2, 5, 48).sum(2) @ self.team).repeat_interleave(5, 1)
        head = F.silu(a @ self.local + team * (self.key != "solo")) @ self.readout + self.base
        return head.view(n, m, 10, 32)

    def loss(self, out, live, opp, y, aux):
        phase, fate = y.unbind(-1)

        def ce(p, t):
            return -p.log_softmax(-1).gather(-1, t[..., None]).squeeze(-1)

        bins = out[..., 4:22].unflatten(-1, (3, 6))
        conditional = ce(bins, fate[..., None].expand_as(bins[..., 0]))
        loss = ce(out[..., :4], phase) + conditional.gather(-1, phase.clamp(max=2)[..., None]).squeeze(-1) * (phase < 3)
        raw = F.softplus((1 - 2 * aux) * out[..., 22:])
        loss = loss + raw[..., 0] + raw[..., 1] + raw[..., 2] * aux[..., 1] + raw[..., 3:5].sum(-1)
        if self.key != "aux":
            loss = loss + 0.45 * raw[..., 5:].sum(-1)
        return ((loss * live).sum(-1) / live.sum(-1)).mean(1).sum()

    def predict(self, out, live, opp):
        gate = out[..., :4].softmax(-1)
        bins = out[..., 4:22].unflatten(-1, (3, 6)).softmax(-1)
        joint = gate[..., :3, None] * bins
        direct = out[..., 22:].sigmoid()
        return torch.cat([gate, joint.flatten(-2), direct], -1) * live[..., None]


def fit(x, e, live, opp, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * opp.flatten(1)).flatten(1))
    model = Player(len(tr), key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4),
            live[k],
            opp[k],
        )

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), live[k], opp[k], y[k], aux[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = [model.predict(run(k), live[k], opp[k]) for k in idx.split(48, 1)]
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail", action="store_true")
    detail_mode = parser.parse_args().detail
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(KAURI) as f:
        g = dict(f)

    with np.load(NYSSA) as f:
        h = dict(f)
    with np.load(PECAN) as f:
        b = dict(f)
    for v in (g, h, b):
        np.testing.assert_array_equal(t["r"], v["r"])
    d = development()[0]
    valid = (t["live"][:, V] & t["live"][:, K]).reshape(-1, 10, 5)

    phase, outcome = b["phase"], b["outcome"]
    q = phase == 0
    late = outcome >= 3
    targets = t["targets"]
    aux = np.stack(
        [
            q & late,
            late,
            q,
            q & (outcome % 3 == 2),
            q & (outcome % 3 == 1),
            late | (phase == 3),
            targets[..., 4],
            targets[..., 7],
            targets[..., 3],
            np.where(V.reshape(10, 5)[:, 0] < 5, t["won"][:, None], 1 - t["won"][:, None]),
        ],
        -1,
    )
    args = (tensor(t["live"]), tensor(valid), tensor(np.stack([phase, outcome], -1)), tensor(aux.astype("f")))
    for s in ("strict",) if detail_mode else SPLITS:
        split = folds(d, t["r"], s)
        for key in DETAILS if detail_mode else MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = inputs(t, g, h, b, key)
            p = torch.stack([fit(x, e, *args, split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001

            np.testing.assert_allclose(p[..., :4].sum(2), t["live"], atol=2e-6)
            np.testing.assert_allclose(p[..., 4:22].reshape(*phase.shape, 3, 6).sum(3), p[..., :3], atol=2e-6)
            assert not p[~t["live"]].any()
            if key == "duplicate":
                with np.load(path(s, "full")) as f:
                    np.testing.assert_array_equal(p, f["pred"])
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
