"""Five-second coverage as a competition over all living defenders.

At the current focus each CT can occupy one of four distance bands,
be outside or die, conditional on play continuing without a plant.
Estimate these probabilities with a shared head. Integrate the chance
that each player is nearest using conditional independence and uniform
distance within a band. These are soft priors in a learned model, not
assumed constraints on the actual players. Resolution and value use
Cedar's labels and schedule. Development only.

Race and direct use identical inputs and priors with and without
the fight and continuation losses. Graph uses Cedar's original prior
with the same extra features. Plain disables the new band prior while
retaining its auxiliary task. Blank zeros reachable paths, neutral
keeps only static access, peer reassigns directional paths within
side and reverse changes directional weights. Quiet, swap and lag
change the Oak and Pine history blocks only. Round changes sampling.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from cedarnet16 import Cover, create
from cedarpaths16 import FILE
from estuarynet16 import DEVICE, SEEDS, tensor
from gapfresh16 import rotate
from history16 import OUT
from oaknet16 import SIZE, SPLITS, STEPS, setup
from reednet16 import design
from torch import nn
from torch.nn import functional as F

MAIN = ("race", "direct", "graph")
TEST = ("plain", "blank", "neutral", "peer", "reverse", "quiet", "swap", "lag", "round")


def path(s, k):
    return OUT / f"aspennet-{s}-{k}-local.npz"


def labels(z, c):
    r = z["r"]
    use = np.flatnonzero((c["state"] < 5) & z["known"])
    nxt = np.searchsorted(r, r[use] + 1)
    np.testing.assert_array_equal(r[nxt], r[use] + 1)
    with np.load(OUT / "radargrid-local.npz") as f:
        dist = f["dist"][r[nxt], z["focus"][use], -1, 5:, 0]
    band = np.zeros((len(r), 5), int)
    band[use] = np.where(z["live"][nxt, 5:], np.searchsorted([175, 325, 475, 650], dist), 5)
    np.testing.assert_array_equal(band[use] < 4, z["aux"][use, 5:, 0])
    return band


def paths(z, c, k):
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        x = f["x"]
    live = z["live"]
    block = x[:, :, :, [0, 1, 2, 3]].copy()
    if k == "peer":
        block[:, :, :, 1:] = block[np.arange(len(live))[:, None], rotate(live), :, 1:]
    if k == "neutral":
        block[:, :, :, 1:] = 0
    if k == "reverse":
        block[:, :, :, 1:] = x[:, :, :, 4:5]
    if k == "blank":
        block[:] = 0
    route = block.reshape(*live.shape, -1) * live[:, :, None]
    reach = np.exp(-c["dist"] / 850)
    lane = np.stack([reach, reach**2, (c["dist"] <= 650), reach**4], 2)
    local = np.concatenate([route, lane, c["main"][:, :, 8:20]], 2).astype("f")
    assert not local[~live].any()
    return route, local[:, 5:]


def integration():
    # At distance quantile u in bin b a rival must be beyond b or
    # in b above u. Four rivals give degree four in u, so three
    # Gauss-Legendre points integrate the product exactly.
    q, w = np.polynomial.legendre.leggauss(3)
    idx = np.repeat(np.arange(4), 3)
    same = np.arange(6)[:, None] == idx
    later = np.arange(6)[:, None] > idx
    return (same * np.tile(w / 2, 4)).astype("f"), (later + same * np.tile((1 - q) / 2, 4)).astype("f")


def contest(p, held, live, weight, beyond):
    # Each p has four near bins, outside and dead. For every possible
    # nearest player average over the other players' marginal positions.
    mass = p * live[..., None]
    density = mass @ weight
    survival = mass @ beyond + (1 - live[..., None])
    prod = survival.prod(2, keepdim=True)
    all_win = (density * prod / survival.clamp_min(1e-7)).sum(-1)
    old = (mass * held[..., None]).sum(2)
    spare = survival.masked_fill(held[..., None], 1.0)
    sub = (density * spare.prod(2, keepdim=True) / spare.clamp_min(1e-7)).sum(-1)
    after = (sub * old[:, :, 5, None]).masked_fill(held, 0.0)
    before = (all_win - after).masked_fill(held, 0.0).clamp_min(0)
    vacant = (1 - mass[..., :4].sum(-1)).masked_fill(held, 1.0).prod(2)
    site = torch.stack(
        [(all_win * held).sum(-1), before.sum(-1), old[:, :, 4] * vacant, after.sum(-1), old[:, :, 5] * vacant], 2
    )
    return site, torch.stack([before, after], 2)


class Contest(Cover):
    def __init__(self, n, w, ctx, key):
        super().__init__(n, w, ctx, {"graph": "link", "direct": "direct"}.get(key, "joint"))
        self.rank = key not in ("graph", "plain")
        self.graph = key == "graph"
        self.readout = nn.Parameter(torch.zeros(n, 56, 6, device=DEVICE))
        self.bias = tensor([-3.0, -3.0, -3.0, -3.0, 0.0, -2.5])
        self.nodes, self.beyond = map(tensor, integration())

    def forward(self, z, i):
        actor, f, s, sub, d, v = super().forward(z, i)
        n, b = i.shape
        prior = torch.cat([z["local"][i], actor[:, :, 5:]], 3)
        band = (prior.reshape(n, b * 5, -1) @ self.readout).reshape(n, b, 5, 6) + self.bias
        if self.rank:
            site, who = contest(
                band.softmax(-1), z["anchor"][i, ..., 5:], z["live"][i, ..., 5:], self.nodes, self.beyond
            )
            hint = site.clamp_min(0.00001).log() - self.offset[:5]
            if self.key != "direct":
                hint = hint[:, :, None]
            early = s[..., :5]
            shifted = early + hint
            offset = early.logsumexp(-1, keepdim=True) - shifted.logsumexp(-1, keepdim=True)
            s = torch.cat([shifted + offset, s[..., 5:]], -1)
            sub = sub + who.clamp_min(1e-6).log()
        return actor, f, s, sub, d, v, band

    def loss(self, z, y, i, row, col):
        actor, f, s, q, d, v, band = self(z, i)

        def ce(p, y):
            return -F.log_softmax(p, -1).gather(-1, y[..., None]).squeeze(-1)

        target = y["target"][i]
        total = ce(d, target)
        if self.key != "pure":
            seen = y["known"][i]
            j = y["fight"][i]
            k = y["state"][i]
            selected = (k == 1) | (k == 3)
            take = q[row, col, (k == 3).long()]
            extra = ce(take, y["slot"][i].clamp(max=4)) * selected
            if self.key != "direct":
                nxt = (v + self.price()[row, j] + self.income[row, k]).masked_fill(~self.permit[k], -1e4)
                extra = extra + ce(nxt, target) + ce(s[row, col, j], k)
                total = total + 0.55 * ce(f, j)
            else:
                extra = extra + ce(s, k)
            t = F.binary_cross_entropy_with_logits(actor, y["aux"][i], reduction="none")
            personal = (t[:, :, :, :4].sum(3) + 0.6 * t[:, :, :, 4:].sum(3)) * z["live"][i]
            if not self.graph:
                spatial = (ce(band, y["band"][i]) * z["live"][i, ..., 5:]).sum(2)
                extra = extra + 0.25 * spatial * (k < 5)
            total = total + seen * (extra + 0.2 * personal.sum(2))
        return (total * z["weights"][row, i]).mean(1).sum()

    def predict(self, z, i):
        actor, f, s, sub, d, v, band = self(z, i)
        result = dict(direct=d.softmax(-1))
        if not self.graph:
            result["band"] = band.softmax(-1)
        if self.key == "pure":
            return result
        if self.key != "direct":
            conditional = (
                (v[:, :, None, None] + self.price()[:, None, :, None] + self.income[:, None, None])
                .masked_fill(~self.permit, -1e4)
                .softmax(-1)
            )
            site = s.softmax(-1)
            fight = f.softmax(-1)
            joint = fight[..., None] * site
            status = joint.sum(2)
            byfight = (site[..., None] * conditional).sum(3)
            result.update(fight=fight, byfight=byfight, chain=(fight[..., None] * byfight).sum(2))
        else:
            status = s.softmax(-1)
        who = sub.softmax(-1) * status[:, :, [1, 3], None]
        spots = who.sum(2) + status[:, :, :1] * z["anchor"][i, ..., 5:]
        return dict(result, state=status, who=who, spots=spots, actor=actor.sigmoid() * z["live"][i, ..., None])


def one(prep, key, seed):
    tr, te, z, y = prep
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    row = tensor(np.arange(n))[:, None]
    col = tensor(np.arange(SIZE))[None]
    net = Contest(n, z["x"].shape[-1], z["ctx"].shape[-1], key)
    net.backup = tensor(np.isin(np.arange(8), [1, 3, 4]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.07, fused=True)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    for i in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        loss = net.loss(z, y, i, row, col)
        loss.backward()
        opt.step()
    m = te.sum(1).max()
    held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
    loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
    back = tensor(np.argsort(np.where(te)[1]))
    net.eval()
    with torch.no_grad():
        parts = [net.predict(z, i) for i in held.split(64, 1)]
        return {k: torch.cat([u[k] for u in parts], 1)[loc][back].cpu().numpy() for k in parts[0]}


def run(z, a, c, s, key):
    start = time.monotonic()
    route, local = paths(z, c, key)
    base = np.concatenate([z["base"], c["main"], c["anchor"][..., None].astype("f"), route], 2)
    prep = setup(design(dict(z, base=base), a, key), key, s)
    prep[2].update(possible=tensor(a["possible"]), anchor=tensor(c["anchor"]), local=tensor(local))
    prep[3].update(state=tensor(c["state"]), slot=tensor(c["slot"]), fight=tensor(z["code"]), band=tensor(c["band"]))
    use = prep[1].any(0)
    pred = [one(prep, key, seed) for seed in SEEDS]
    out = {k: np.mean([p[k] for p in pred], 0) for k in pred[0]}
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 + 1e-6
        if k not in ("actor", "who", "spots"):
            np.testing.assert_allclose(v.sum(-1), 1, atol=1e-6)
    if key != "pure":
        np.testing.assert_allclose(out["who"].sum(2), out["state"][:, [1, 3]], atol=1e-6)
        np.testing.assert_allclose(out["spots"].sum(1), out["state"][:, [0, 1, 3]].sum(1), atol=1e-6)
        assert not out["who"].sum(1)[c["anchor"][use, 5:]].any()
        assert not out["spots"][~z["live"][use, 5:]].any()
    np.savez(path(s, key), r=z["r"][use], **out)
    print(
        s, key, round(time.monotonic() - start, 2), "s", torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, a, c = create()
    c["band"] = labels(z, c)
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            run(z, a, c, s, key)
