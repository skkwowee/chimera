"""Citrine. Competing friendly first-screen forecasts without enemy positions.

Beryl's +32 development risk set. Time bins 8..32, 40..56, 64..96.
Forecast which teammate has the first unique estimated screen, then
whether they fire within one second of it and hit a sampled opponent.
Cross no shot, shot without hit, hit with survival, death without
trade and death with trade. Death horizon one second from sample,
trade is another teammate killing the gun killer by opposing gun
strictly later and within a second of death. No survival requirement
on that responder. Round end truncates events. Ties share the null.

Primary strict summed Brier on who sees, fires, hits a sampled rival
and survives, plus none. Chain uses time-specific competing hazards,
conditional shot outcome, then conditional death or trade. Direct
normalizes all player-time-outcome combinations at once. Parallel
keeps hazards but shares conversion across bins. Shared model class,
shared initialization. Auxiliary friendly winner head on all training
rows. Average probabilities across three seeds. Only friendly features
from Beryl and anonymous report estimates through the pause. Each fold
has its own weights and normalization. No evaluation labels for fitting.
"""

import time

import numpy as np
import torch
from citrinebank16 import OUT, SPLITS, load
from estuarynet16 import DEVICE, SEEDS, tensor
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "direct", "parallel", "motion", "wrong")
TEST = ("timing", "rotate", "prior", "step", "gun", "backward", "control", "sight", "body", "team", "solo")
STEPS = 152
BATCH = 64


def path(s, key):
    return OUT / f"citrinenet-{s}-{key}-local.npz"


def dense(z, v):
    out = np.zeros((len(z["r"]), 5, *v.shape[1:]), v.dtype)
    out[z["g"], z["slot"] % 5] = v
    return out


def features(z, key):
    form = key if "form_" + key in z else "full"
    x = z["form_" + form]
    # Keep audio dimensions in their original positions for ablations.
    if form in ("motion", "timing", "step", "gun", "rotate_step", "rotate_gun", "wrong", "rotate", "prior"):
        body = x[:, :48]
        info = x[:, 64:]
        x = np.c_[body, info, np.zeros((len(x), 20 - info.shape[1]), "f"), x[:, 48:64]]
    if form in ("control", "sight", "body"):
        x = np.pad(x, ((0, 0), (0, 84 - x.shape[1])))
    if key == "team":
        x = x.copy()
        start = z["size"].cumsum() - z["size"]
        x[:, 48:68] = np.maximum.reduceat(x[:, 48:68], start, axis=0)[z["g"]]
    assert x.shape == (len(z["g"]), 84) and np.isfinite(x).all()
    return dense(z, x)


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    lo, hi = np.searchsorted(raw[:, 0], [z["r"], z["r"] + 1])
    trade = np.full(len(lo), 999)
    for h in np.flatnonzero(z["fall"] < 999):
        _, tick, a, b, w, k, _ = raw[lo[h] : hi[h]].T
        dt = tick - z["tick"][h]
        killed = (k == 1) & (w == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        victim = z["name"][h]
        source = a[killed & (b == victim) & (dt == z["fall"][h])]
        if len(source) != 1:
            continue
        reply = killed & (a != victim) & (b == source[0]) & (dt > z["fall"][h]) & (dt <= z["fall"][h] + 64)
        if reply.any():
            trade[h] = dt[reply].min()
    outcome = (z["fire"] < 999).astype(int) + (z["hp"] < 999)
    end = (z["fall"] < 999).astype(int) + (trade < 999)
    group = np.searchsorted([32, 56, 96], z["lag"])
    index = ((z["name"] % 5 * 3 + group) * 3 + outcome) * 3 + end
    code = np.where(z["event"], index, 135)
    assert np.array_equal(code < 135, z["target_screen"])
    assert np.array_equal((code < 135) & (code % 9 == 6), z["target_survive"])
    print("observed", np.bincount(group), np.bincount(code[code < 135] % 9, minlength=9), flush=True)
    return code, trade


class Race(nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def w(a, b, k=1.0):
            return nn.Parameter(torch.randn(n, a, b, device=DEVICE) * (k / a**0.5))

        self.key = key
        self.state = w(width, 48)
        self.join = w(96, 32)
        self.bias = nn.Parameter(torch.zeros(n, 1, 32, device=DEVICE))
        self.head = w(32, 39, 0.32)
        self.win = w(32, 1, 0.35)
        self.raw = nn.Parameter(torch.zeros(n, 1, 39, device=DEVICE))
        self.cost = tensor(np.array([-3.1, -3.9, -3.8], "f"))
        self.fires = tensor(np.log(np.array([0.22, 0.28, 0.50], "f")))
        self.ends = tensor(np.log(np.array([0.75, 0.20, 0.05], "f")))

    def forward(self, x, live):
        n, m = x.shape[:2]
        keep = live[..., None]

        def pool(a):
            return (a * keep).sum(2) / keep.sum(2).clamp_min(1)

        a = F.silu(x.flatten(1, 2) @ self.state).view(n, m, 5, 48)
        other = pool(a)[:, :, None].expand_as(a)
        if self.key == "solo":
            other = other * 0
        h = F.silu(torch.cat([a, other], -1).flatten(1, 2) @ self.join + self.bias)
        win = (pool(h.view(n, m, 5, 32)) @ self.win).squeeze(-1)
        raw = (h @ self.head + 4 * self.raw).view(n, m, 5, 3, 13)
        first = (raw[..., 0] + self.cost).masked_fill(~live[..., None], -1.0e4)
        later = raw[..., 1:]
        if self.key == "parallel":
            later = later.mean(3, keepdim=True).expand_as(later)
        fire = later[..., :3] + self.fires
        end = later[..., 3:].view(n, m, 5, 3, 3, 3) + self.ends
        if self.key == "direct":
            law = first[..., None, None] + fire[..., None] + end
            return F.pad(law.flatten(2), (0, 1)).log_softmax(-1), win
        score = F.pad(first.transpose(2, 3), (0, 1)).log_softmax(-1)
        none = score[..., 5]
        prior = F.pad(none[..., :-1].cumsum(-1), (1, 0))
        start = score[..., :5].transpose(2, 3) + prior[:, :, None]
        law = start[..., None, None] + fire.log_softmax(-1)[..., None] + end.log_softmax(-1)
        return torch.cat([law.flatten(2), none.sum(2, keepdim=True)], -1), win


def fit(x, live, y, code, split, key, seed, model=Race):
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = (tensor(tr)[:, :, None] & live[None]).flatten(1).float()
    w = w / w.sum(1, keepdim=True)
    u = x.flatten(0, 1)
    mean = (w @ u)[:, None, None]
    scale = ((w @ u.square())[:, None, None] - mean.square()).clamp_min(0.0025).rsqrt()
    net = model(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.15, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))

    def forward(k):
        return net(((x[k] - mean) * scale).clamp(-4, 4), live[k])

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        law, win = forward(k)
        ll = -law.gather(-1, code[k, None]).squeeze(-1)
        aux = F.binary_cross_entropy_with_logits(win, y[k], reduction="none")
        loss = (ll + 0.35 * aux).mean(1).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        m = te.sum(1).max()
        idx = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        mask = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        preds = []
        for k in idx.split(BATCH, 1):
            q, v = forward(k)
            preds.append(torch.cat([q.exp(), v.sigmoid()[..., None]], -1))
        return torch.cat(preds, 1)[mask][tensor(np.argsort(np.where(te)[1]))]


def run(models=MAIN, tests=TEST, model=Race, dest=path, build=features):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    code = labels(z)[0]
    live = dense(z, np.ones(len(z["g"]), bool))
    y = tensor(z["win"].astype("f"))
    for s, choices in [(s, models) for s in SPLITS] + [("strict", tests)]:
        split = z["train_" + s], z["test_" + s]
        for key in choices:
            now = time.monotonic()
            x = tensor(build(z, key))
            pred = (
                torch.stack([fit(x, tensor(live), y, tensor(code), split, key, seed, model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1
            np.testing.assert_allclose(pred[:, :136].sum(1), 1.0, atol=2.0e-6)
            assert not pred[:, :135].reshape(-1, 5, 27)[~live].any()
            np.savez(dest(s, key), r=z["r"], tick=z["tick"], side=z["side"], pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run()
