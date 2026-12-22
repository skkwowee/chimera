"""Maghemite. Who engages which target after a teammate dies?

Predict three distributions from the same reading. First quiet
rival to shoot anywhere, then first quiet rival to deal opposing
gun HP and whom they hit, then which rival trades the shooter,
trader survival and whether the original shooter kills again.
Trade and double include players already firing. Other targets
do not interrupt the trade clock. Learn from all live races.

A cell connects a rival to any of the killer's living teammates
or the killer. Predict firing from pooled opponent pressure and
a joint directed hit from individual cells. Share those states
with the trade readout. The chain adjusts hit odds for whether
the first shot came from the same rival, then trade odds for
whether the first hit was by that rival and on the killer.
Integrate predicted branches per seed. Direct fits the same
three tasks without those adjustments. Pool replaces each cell
by the same maxima across targets while retaining legal masks
and the killer flag. Controls alter the cell probes only, keeping
the original killer-versus-rival summaries throughout except for
Mute. Development spectator information. No perception labels.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitebank16 import window
from hausmannitegate16 import outcomes
from maghemitebank16 import FILE as BANK
from maghemitebank16 import OUT
from maghemitechain16 import BATCH, CACHE, SEEDS, STEPS, F, development, features, groups, labels, read, tensor, torch

FILE = CACHE / "maghemitepair-choice-local.npz"
MAIN = ("link", "direct", "pool")
TEST = ("wrong", "stale", "mute", "static", "free")


def target(z):
    quiet, times = labels(z)
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 96)
    _, t, i, j, g, k, hp = e.T
    delay = t - z["tick"][a]
    ok = (k == 0) & (hp > 0) & (g == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (j // 5 == z["killer"][a] // 5)
    ok &= quiet[a, i % 5] & (delay <= 96 - z["age"][a])
    hit = np.full((len(quiet), 5, 5), 999)
    np.minimum.at(hit, (a[ok], i[ok] % 5, j[ok] % 5), delay[ok])
    np.testing.assert_array_equal(hit[np.arange(len(quiet)), :, z["killer"] % 5], times[:, 1])

    def event(lag):
        first = lag.min(1)
        ties = (lag == first[:, None]) & (lag < 999)
        return np.c_[ties / ties.sum(1, keepdims=True).clip(1), first == 999]

    y = np.c_[event(times[:, 0]), event(hit.reshape(-1, 25)), np.eye(22)[outcomes(z)]].astype("f")
    return quiet, hit, y


def inputs(z, b, key, quiet):
    x = features(z, "muted" if key == "mute" else "period")
    v = b[key if key in ("wrong", "stale") else "fresh"]
    w = b["cue"]
    base = b["base"]
    if key == "static":
        v = np.zeros_like(v)
    if key == "mute":
        w = np.zeros_like(w)
    edges = np.concatenate([base, v, w], 3)
    if key == "pool":
        edges[:, :, :, 1:] = edges[:, :, :, 1:].max(2, keepdims=True)
    if key == "free":
        edges[:, :, :, 1:] = 0
    edges *= b["possible"][:, :, :, None]
    return tensor(np.concatenate([x, quiet[:, :, None]], 2).astype("f")), tensor(edges)


class Match(torch.nn.Module):
    def __init__(self, n, width, pair, key):
        super().__init__()

        def weight(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.left = weight(width, 40, 1.45)
        self.edge = weight(pair, 24, 1.5)
        self.mix = weight(64, 7, 0.43)
        self.meet = weight(24, 2, 0.5)
        self.cost = tensor(np.array([-3.6, -4.7, -5.8, -6.3], "f"))
        self.link = key != "direct"
        self.adjust = torch.nn.Parameter(tensor(np.array([1.7, -0.6, -4.5], "f")[None].repeat(n, 0)))
        self.reply = torch.nn.Parameter(tensor(np.array([3.6, -1.1, 0.1, -0.15, -1.3], "f")[None].repeat(n, 0)))
        src = np.arange(6)[:, None]
        self.firecode = tensor(np.where(src == 5, 2, (src != np.arange(25)[None] // 5).astype(int)))
        c = (np.arange(22) % 11) // 2
        s = np.arange(11)[:, None]
        self.exchange = tensor(np.where(s == 10, 4, s % 2 * 2 + (s // 2 != c)).astype("int64"))
        self.traded = tensor((c != 5).astype("f"))

    def forward(self, x, edges, possible, quiet):
        n, t = x.shape[:2]
        duel = F.dropout(F.silu(x.flatten(1, 2) @ self.left), 0.16, self.training)
        h = F.dropout(F.silu(edges.flatten(1, 3) @ self.edge), 0.14, self.training)
        pair = (h @ self.meet).view(n, t, 5, 5, 2)
        pooled = (h.view(n, t, 5, 5, 24) * possible[..., None]).amax(3)
        v = (torch.cat([duel, pooled.flatten(1, 2)], 2) @ self.mix).view(n, t, 5, 7)
        valid = possible.any(3)
        fire = (pair[..., 0].masked_fill(~possible, -80.0)).logsumexp(3) + v[..., 0] - 3.7
        fire = F.pad(fire.masked_fill(~quiet, -80.0), (0, 1))
        raw = pair[..., 1] + v[..., 1, None] - 4.3
        hit = F.pad(raw.masked_fill(~(quiet[..., None] & possible), -80.0).flatten(2), (0, 1))
        multi = v[..., 2].masked_fill(~valid, -80.0).logsumexp(2) - 4.2
        logits = (v[..., 3:] + self.cost).masked_fill(~valid[..., None], -80.0).view(n, t, 5, 2, 2)
        trade = torch.cat(
            [logits.transpose(2, 3).flatten(3), torch.stack([torch.zeros_like(multi), multi], 2).unsqueeze(-1)], 3
        ).flatten(2)
        p = fire.log_softmax(-1)
        dh = F.pad(self.adjust[:, self.firecode], (0, 1)) * float(self.link)
        dt = self.reply[:, self.exchange] * self.traded * float(self.link)
        q = (hit[:, :, None, :] + dh[:, None]).log_softmax(-1)
        r = (trade[:, :, None, :] + dt[:, None]).log_softmax(-1)
        return p, q, r


def reduce(hit, killer):
    pair = hit[..., :25].unflatten(-1, (5, 5))
    focus = (pair * killer).sum(-1)
    rest = (pair * (1 - killer)).sum(-1)
    return torch.cat([torch.stack([focus, rest], -1).flatten(-2), hit[..., 25:]], -1)


def fit(x, edge, possible, quiet, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Match(len(tr), x.shape[-1], edge.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        target = y[h]
        inputs = edge[h]
        p, q, r = net(x[h], inputs, possible[h], quiet[h])
        a, b, c = target.split([6, 26, 22], -1)
        who = reduce(b, inputs[..., 0])
        loss = (
            -0.55 * (a * p).sum(-1)
            - 0.75 * ((b.unsqueeze(2) * q).sum(-1) * a).sum(-1)
            - ((c.unsqueeze(2) * r).sum(-1) * who).sum(-1)
        )
        (loss.sum() / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, w in zip(avg, net.parameters(), strict=True):
                    v.add_(w)
    net.eval()
    with torch.no_grad():
        for v, w in zip(avg, net.parameters(), strict=True):
            w.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for h in ix.split(40, 1):
            inputs = edge[h]
            p, q, r = net(x[h], inputs, possible[h], quiet[h])
            f = p.exp()
            hp = (q.exp() * f[..., None]).sum(2)
            end = (r.exp() * reduce(hp, inputs[..., 0])[..., None]).sum(2)
            out.append(torch.cat([f, hp, end], 2))
        return torch.cat(out, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    quiet, lag, actual = target(z)
    with np.load(BANK) as f:
        b = dict(f)
    for k in ("r", "tick", "killer"):
        np.testing.assert_array_equal(b[k], z[k])
    assert not ((lag < 999) & ~b["possible"]).any()
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    y = tensor(actual)
    ok = tensor(b["possible"])
    use = tensor(quiet)
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x, edges = inputs(z, b, key, quiet)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, edges, ok, use, y, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            for v in (q[:, :6], q[:, 6:32], q[:, 32:]):
                np.testing.assert_allclose(v.sum(1), 1, atol=2e-6)
            assert (q[:, 6:31].reshape(lag.shape)[~(b["possible"] & quiet[:, :, None])] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = (q - actual) ** 2
            here = (z["dt"] == 16) & quiet.any(1)
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                [round(float(v[here].sum(1).mean()), 6) for v in (cost[:, :6], cost[:, 6:32], cost[:, 32:])],
                flush=True,
            )
        del x, edges
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
