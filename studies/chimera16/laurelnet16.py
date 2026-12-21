"""Laurel · compete ten firing clocks at a preplant pause.

Fixed primary before fitting. Strict held summed Brier over 12 next
shot outcomes at pauses with living gunfire but no opposing gun HP in
the previous second. Compare Sequence against Timer. The classes are
a unique shooter by tick eight (ten), tied earliest shots or silence.
All pauses enter training. No first injury required. The clock law
comes from outer training with same-series subtraction, even for
training examples. A network updates each actor's probability of
firing by eight, retaining the relative empirical probability of each
tick. Under conditional independence, multiply one player's chance of
firing at tick j by every other player's chance of firing later. The
remaining event mass after silence is a tie. Direct estimates the same
12 categories in parallel. Both orders and the unadjusted clock are
reported. Never use the actual first shot at inference.

The shared Kauri Direct model forecasts first exchange, first kill,
trade and survival over three seconds. A short extra head predicts
the opening firearm damage link through tick eight. Weight edge odds
by the source's predicted probability of firing. Free drops that
weight. The result is a normalized competing score and is not
constrained to be a joint distribution with the firing head.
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
from kauribank16 import FILE
from kaurinet16 import Duel, features
from laurelbank16 import FILE as CUE
from laurelbank16 import path as lawpath
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F

MAIN = ("sequence", "timer", "age")
TEST = ("period", "family", "rhythm", "free", "shift", "peer", "silent", "wrong", "static", "no_view", "solo")
STEPS = 124
BATCH = 48


def path(s, key):
    return OUT / f"laurelnet-{s}-{key}-local.npz"


def design(t, g, key):
    x, e = features(t, g, key)
    # Actor i's own and opposing lines. All masks include both alive.
    valid = tensor(t["live"][:, V] & t["live"][:, K])
    r = e.view(len(x), 10, 5, -1)
    base = r[:, :, :, [2, 3, 9, 10, 11, 12, 27, 29, 31, 33, 34, 35, 64, 66, 80, 82]]
    peak = (base * valid.view(len(x), 10, 5, 1)).amax(2)
    return torch.cat([x, peak], -1), e


class Race(Duel):
    def __init__(self, n, key):
        super().__init__(n, "direct")
        self.key = key
        self.actor = nn.Parameter(torch.randn(n, 64, 32, device=DEVICE) / 8.0)

        def weight(i, j, scale=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * scale / (i**0.5))

        self.clock = weight(64, 24)
        self.offset = nn.Parameter(torch.zeros(n, 1, 24, device=DEVICE))
        self.order = weight(24, 8, 0.32)
        self.impact = weight(96, 16)
        self.damage = weight(16, 1, 0.37)

    def race(self, q):
        # q includes silence as bin 8. log product avoids dividing
        # by vanishing probabilities when several actors are active.
        tail = q.flip(-1).cumsum(-1).flip(-1)[..., 1:].clamp(min=1.0e-12, max=1.0).log()
        others = (tail.sum(2, keepdim=True) - tail).exp()
        unique = (q[..., :8] * others).sum(-1)
        silence = q[..., 8].prod(2, keepdim=True)
        tie = (1 - silence - unique.sum(2, keepdim=True)).clamp(min=0.0)
        p = torch.cat([unique, tie, silence], 2)
        return p / p.sum(2, keepdim=True)

    def step(self, x, e, live, valid, law):
        n, m = x.shape[:2]
        inp = torch.cat([x, 4 * law[..., :8]], -1)
        main = super().forward(inp, e, live, valid)
        raw = (F.silu(inp.flatten(1, 2) @ self.clock + self.offset) @ self.order).view(n, m, 10, 8)
        # Update the odds of any shot. Keep its conditional timing.
        eta = law[..., :8].sum(-1).clamp(1.0e-7, 1 - 1.0e-7)
        logit = torch.logit(eta) + raw[..., 0]
        fire = logit.sigmoid() * live
        shape = law[..., :8] / law[..., :8].sum(-1, keepdim=True).clamp(min=1.0e-30)
        q = torch.cat([shape * fire[..., None], 1 - fire[..., None]], -1)
        unique = (raw[..., 1] - 4).masked_fill(~live, -1.0e4)
        tie = (raw[..., 2] * live).sum(2, keepdim=True) * 0.35 - 5.5
        direct = F.pad(torch.cat([unique, tie], 2), (0, 1))
        h = (F.silu(e.flatten(1, 2) @ self.impact) @ self.damage).view(n, m, 50)
        if self.key == "free":
            score = h + raw[:, :, self.k, 3] - 7.0
        else:
            score = h + raw[:, :, self.k, 3] + F.logsigmoid(logit[:, :, self.k]) - 3.2
        hit = F.pad(score.masked_fill(~valid, -1.0e4), (0, 1))
        return main, q, logit, direct, hit

    def cost(self, p, valid, live, y, aux, first, short, shot):
        outputs, q, logit, direct, hit = p
        loss = super().loss(outputs, live, valid, y, aux)

        def ce(p, k):
            return -p.log_softmax(2).gather(2, k[..., None]).squeeze(2)

        actor = F.binary_cross_entropy_with_logits(logit, shot, reduction="none")
        add = (actor * live).sum(2) + 0.42 * ce(direct, first) + 0.7 * ce(hit, short)
        return loss + add.mean(1).sum()

    def evaluate(self, p, valid, live, law):
        main, q, logit, direct, hit = p
        old = super().predict(main, live, valid)[:, :, :274]
        prior = torch.cat([law[..., :8] * live[..., None], torch.where(live, law[..., 8], 1.0)[..., None]], 3)
        return torch.cat([old, self.race(q), direct.softmax(2), self.race(prior), hit.softmax(2), q.flatten(2)], 2)


def fit(x, e, live, valid, y, aux, first, short, shot, meta, split, key, seed):
    tr, te = split
    table, loc = meta
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    w = tensor(tr.astype("f"))
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    em, es = standard(e.flatten(0, 1), (w[..., None] * valid).flatten(1))
    model = Race(n, key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.2, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    fold = torch.arange(n, device=DEVICE)[:, None, None]

    def run(k):
        law = table[fold, loc[k]]
        a = ((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4)
        b = ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-4, 4)
        return model.step(a, b, live[k], valid[k], law), law

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        p, _ = run(k)
        loss = model.cost(p, valid[k], live[k], y[k], aux[k], first[k], short[k], shot[k])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = []
        for k in idx.split(96, 1):
            p, law = run(k)
            result.append(model.evaluate(p, valid[k], live[k], law))
        return torch.cat(result, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(FILE) as f:
        g = dict(f)
    with np.load(CUE) as f:
        z = dict(f)
    np.testing.assert_array_equal(t["r"], g["r"])
    np.testing.assert_array_equal(t["r"], z["r"])
    d = development()[0]
    valid = t["live"][:, V] & t["live"][:, K]
    short = np.where((g["hp"] > 0) & (g["lag"] <= 8), g["first"], 50)
    ix = np.flatnonzero(short < 50)
    assert (t["when"][ix, K[short[ix]]] <= g["lag"][ix]).all()
    args = (
        tensor(t["live"]),
        tensor(valid),
        tensor(np.c_[g["start"], g["gun"], g["kill"], g["result"], t["reply"], np.isin(t["end"], [2, 5])]),
        tensor(t["targets"]),
        tensor(z["first"]),
        tensor(short),
        tensor((z["target"] < 8).astype("f")),
    )
    for s in SPLITS:
        split = folds(d, t["r"], s)
        with np.load(lawpath(s)) as f:
            np.testing.assert_array_equal(f["r"], t["r"])
            np.testing.assert_array_equal(f["train"], split[0])
            np.testing.assert_array_equal(f["hold"], split[1])
            table = {key: tensor(f[key]) for key in ("sequence", "period", "timer", "age", "family", "rhythm")}
            lookup = f["lookup"]
        for key in MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, e = design(t, g, key)
            law = table.get(key, table["sequence"])
            if key == "shift":
                law = law[:, :, [7, 0, 1, 2, 3, 4, 5, 6, 8]]
            loc = np.take_along_axis(lookup, t["peer"], axis=1) if key == "peer" else lookup
            p = (
                torch.stack([fit(x, e, *args, (law, tensor(loc)), split, key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(p).all() and p.min() > -1.0e-6 and p.max() <= 1.000001
            for a, b in ((0, 51), (51, 152), (156, 163), (173, 194), (274, 286), (286, 298), (298, 310), (310, 361)):
                np.testing.assert_allclose(p[:, a:b].sum(1), 1, atol=2.0e-6)
            assert not p[:, :50][~valid].any()
            assert not p[:, 310:360][~valid].any()
            assert not p[:, 274:284][~t["live"]].any()
            np.testing.assert_allclose(p[:, 361:].reshape(-1, 10, 9).sum(2), 1, atol=1.0e-6)
            np.testing.assert_allclose(p[:, 163:173].sum(1), p[:, [158, 159, 161, 162]].sum(1), atol=1.0e-6)
            np.savez(path(s, key), r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
