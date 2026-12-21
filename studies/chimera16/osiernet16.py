"""Osier. Is an additional second of warning possible?

Fixed primary. Strict all-clock Brier for each living player's death
after tick 64 through 320. Earlier deaths are negatives. Compare
Sequence to a direct three-class forecast (early, delayed, neither)
trained in the very same network. Every readout has the same 50 edges,
new directed pressure messages pooled over adversaries per player,
individual cues and team messages. Sequence integrates the first two
casualties and estimates remaining risk. Separate timing heads handle
a second death following an early loss and early residual deaths.
Only training losses see realized sequence positions. Direct contact
forecasts cover first opposing gun HP by three seconds, dealt vs
received, with ties assigned to dealt. Use spectator dev data only.

Now repeats current pressure at all earlier frames. Permute assigns
the preceding pressure track to a different living opponent. Stale
repeats the oldest pose instead of the two intermediate ones. These
changes affect the new edge messages only. NoHistory removes that
message, retaining all Nyssa inputs. Listener controls use Iroko.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from irokobank16 import BANK, K, V
from kauribank16 import FILE as KAURI
from kauribank16 import REV
from merantibank16 import FILE
from merantinet16 import rates
from nyssabank16 import FILE as NYSSA
from nyssanet16 import Chain, design
from osierbank16 import FILE as OSIER
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("sequence", "now")
TEST = ("nohistory", "permute", "stale", "static", "reverse", "wrong", "silent", "team", "gun", "step")
STEPS = 132
BATCH = 48


def path(s, key):
    return OUT / f"osiernet-{s}-{key}-local.npz"


def message(t, g, h, b, key):
    x, e = design(t, g, h, key)
    tracks = b["track"]
    if key in ("now", "permute", "stale"):
        tracks = tracks.copy()
        if key == "now":
            tracks[:, :, :3] = tracks[:, :, 3:4]
        if key == "stale":
            tracks[:, :, 1:3] = tracks[:, :, :1]
        if key == "permute":
            peer = 5 * V + t["peer"][:, K] % 5
            tracks[:, :, :3] = tracks[np.arange(len(x))[:, None], peer, :3]
    tracks = tensor(tracks.reshape(len(x), 50, 32))
    return x, torch.cat([e, tracks, tracks[:, REV]], -1)


class Track(Chain):
    def __init__(self, n, key, prior):
        super().__init__(n, key, prior)

        def weight(i, j, s=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * s / i**0.5)

        self.actor = weight(96, 32)
        self.context = weight(96, 24)
        self.readout = weight(160, 24)
        self.blank = nn.Parameter(torch.zeros(n, 1, 24, device=DEVICE))
        self.current = weight(96, 32)
        self.side = weight(32, 32, 0.32)
        self.gate = weight(32, 32)
        self.extra = weight(32, 8, 0.32)
        self.priors = tensor([-4.4, -3.4, -1.0, -3.4, -4.0, -4.0, -3.6, -3.6])
        self.blank_history = key == "nohistory"

    def forward(self, x, z, e, live, opp):
        n, m = x.shape[:2]
        u = F.silu(e.flatten(1, 2) @ self.readout + self.blank).view(n, m, 10, 5, 24)
        message = u.masked_fill(~opp[..., None], -1.0e4).amax(3) * live[..., None]
        if self.blank_history:
            message = message * 0
        combined = torch.cat([x, message], -1)
        main = super().forward(combined, z, e[..., :96], live, opp)
        a = F.dropout(F.silu(combined.flatten(1, 2) @ self.current), 0.2, self.training) * live.reshape(n, m * 10, 1)
        team = (a.view(n, m * 2, 5, 32).sum(2) @ self.side).repeat_interleave(5, 1)
        head = (F.silu(a @ self.gate + team) @ self.extra).view(n, m, 10, 8) + self.priors
        return main, head

    def loss(self, out, live, opp, y, labels):
        main, head = out
        core = super().loss(main, live, opp, y[..., :7], labels[..., :10])
        early = labels[..., 10]
        first = y[..., 0]
        second = y[..., 6]

        def ce(p, t):
            return -F.pad(p, (1, 0)).log_softmax(-1).gather(-1, t[..., None]).squeeze(-1)

        direct = ce(head[..., :2], (2 * labels[..., 8] - early).long())
        contact = ce(head[..., 4:], y[..., 7:])
        risk = head[..., 2:4]
        # Estimate early share among second victims after an early first,
        # and among residual deaths outside the first and second slots.
        mask = (first < 20) & (first % 2 == 0)
        sec = (second[..., None] == self.ids) & mask[..., None]
        rest = (labels[..., 8] > 0) & (labels[..., 9] == 0)
        phase = F.softplus((1 - 2 * early[..., None]) * risk) * torch.stack([sec, rest], -1)
        extra = (phase.sum(-1) + (direct + 0.65 * contact) * live).sum(-1)
        return core + 0.42 * extra.mean(1).sum()

    def predict(self, out, live, opp):
        main, head = out
        base = super().predict(main, live, opp)
        _, h, _, _ = main
        n, m = live.shape[:2]
        early = base[..., 41:61:2]
        # Given a first loss in tick 1..64, candidate second odds.
        choice = h[..., [0, 2]].transpose(2, 3).repeat_interleave(5, 2)
        allow = live[:, :, None, :] & (self.ids[:, None] != self.ids)
        rates = F.pad(choice.masked_fill(~allow, -1.0e4), (0, 1)).softmax(-1)
        second = (rates[..., :10] * early[..., None]).sum(2)
        used = base[..., 41:61].reshape(n, m, 10, 2).sum(3) + base[..., 66:76]
        resid = (base[..., 77:87] - used).clamp(min=0)
        snap = early + second * head[..., 2].sigmoid() + resid * head[..., 3].sigmoid()
        late = (base[..., 77:87] - snap).clamp(min=0)
        direct = F.pad(head[..., :2], (1, 0)).softmax(-1)[..., 1:] * live[..., None]
        contact = F.pad(head[..., 4:], (1, 0)).softmax(-1)[..., 1:] * live[..., None]
        return torch.cat([base[..., :98], late, direct.flatten(2), contact.flatten(2)], 2)


def fit(x, z, e, live, opp, y, aux, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * opp.flatten(1)).flatten(1))
    zm, zs = standard(z, w)
    model = Track(len(tr), key, rates(w, y[:, 1], y[:, 5], key))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4),
            ((z[k] - zm) * zs).clamp(-4, 4),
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
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(KAURI) as f:
        g = dict(f)
    with np.load(FILE) as f:
        a = dict(f)
    with np.load(NYSSA) as f:
        h = dict(f)
    with np.load(OSIER) as f:
        b = dict(f)
    for v in (g, a, h, b):
        np.testing.assert_array_equal(t["r"], v["r"])
    d = development()[0]
    valid = (t["live"][:, V] & t["live"][:, K]).reshape(-1, 10, 5)
    args = (
        tensor(np.pad(t["roster"], ((0, 0), (0, 56 - t["roster"].shape[1])))),
        tensor(t["live"]),
        tensor(valid),
        tensor(np.c_[t["start"], a["route"], t["won"], t["author"], t["reply"], a["path"], h["second"], b["label"]]),
        tensor(
            np.concatenate(
                [t["targets"], (a["lag"] < 999)[..., None], h["used"][..., None], (a["lag"] <= 64)[..., None]], 2
            ).astype("f")
        ),
    )
    for s in SPLITS:
        split = folds(d, t["r"], s)
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = message(t, g, h, b, key)
            p = torch.stack([fit(x, args[0], e, *args[1:], split, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for lo, hi in ((0, 7), (7, 20), (41, 62), (66, 77), (87, 98)):
                np.testing.assert_allclose(p[:, lo:hi].sum(1), 1, atol=2.0e-6)
            if not key.endswith("parallel"):
                np.testing.assert_allclose(p[:, 1:4].sum(1), p[:, 8:14].sum(1), atol=1.0e-6)
            assert not p[:, 21:31][~t["live"]].any()
            assert not p[:, 77:87][~t["live"]].any()
            assert (p[:, 98:108] <= p[:, 77:87] + 1e-6).all()
            assert not p[:, 98:108][~t["live"]].any()
            assert p.shape[1] == 168
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
