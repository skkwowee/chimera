"""Competing first losses, exact return kills and four possible casualty
patterns. All future labels stop at the Escrow preplant deadline."""

import numpy as np
from crocoitecontestjoint16 import TEN, packed
from crocoiteescrowten16 import OUT, ROOT, development, g, prepare, sample, torch
from crocoiterescuenet16 import F, tensor

FILE = ROOT / "crocoitecontestpath-order-local.npz"


def layout(z):
    a, design = prepare(z)
    with np.load(TEN) as f:
        for key, value in a.items():
            np.testing.assert_array_equal(value, f[key])
    s, h, u, q, v = [a[k] for k in ("s", "h", "u", "q", "v")]
    i = z["i"][s]
    live = packed(q, v, np.ones(len(q)), len(s)) > 0
    with np.load(OUT / "popfire-local.npz") as f:
        rr, tm, sh, vic, gun, kind, _ = f["events"].T
    valid = (kind == 1) & (vic >= 0)
    key = (100 * rr[valid].astype(np.int64) + vic[valid]) * 10**7 + tm[valid]
    order = np.argsort(key)
    key = key[order]
    source = sh[valid][order]
    weapon = gun[valid][order]
    start = z["t"][s] + h
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1)) - h
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + start[:, None]
    pos = np.searchsorted(key, clock, "right")
    lag = np.r_[key, 10**18][pos] - clock
    death = np.where(live & (lag <= end[:, None]), lag, 999)
    np.testing.assert_array_equal(death[q, v] < 999, a["y"][:, 0])
    first = death.min(1)
    anydeath = first < 999
    victims = (death == first[:, None]) & anydeath[:, None]
    tie = victims.sum(1) > 1
    t = death[:, :5].min(1)
    c = death[:, 5:].min(1)
    both = (t < 999) & (c < 999)
    cell = (t < 999).astype(int) + 2 * (c < 999)
    who = death.argmin(1)
    idx = np.arange(len(s))
    killer = np.r_[source, -1][pos[idx, who]]
    gunfight = np.r_[weapon, 0][pos[idx, who]] == 1
    target = killer.clip(0, 9)
    reply = death[idx, target]
    back = np.r_[source, -1][pos[idx, target]]
    trade = (
        anydeath
        & ~tie
        & gunfight
        & (killer >= 0)
        & (killer // 5 != who // 5)
        & (reply > first)
        & (reply < 999)
        & (back >= 0)
        & (back // 5 != target // 5)
        & (np.r_[weapon, 0][pos[idx, target]] == 1)
    )
    assert both[trade].all()
    # none, T only, CT only, T then CT (other/trade), reverse (other/trade),
    # simultaneous losses across teams. Same-team ties have no unique killer.
    path = np.where(~both, cell, np.where(t == c, 7, np.where(t < c, 3, 5) + trade.astype(int)))
    count = death < 999
    margin = 5 + count[:, 5:].sum(1) - count[:, :5].sum(1)
    timing = np.where(anydeath, (first > 16).astype(int) + (first > 48).astype(int) + 1, 0)
    save = dict(
        s=s,
        h=h,
        u=u,
        i=i,
        cell=cell,
        path=path,
        margin=margin,
        first=first,
        tie=tie,
        who=who,
        killer=killer,
        reply=reply,
        back=back,
        timing=timing,
    )

    def features(mode):
        x = design(mode if mode in ("still", "mute", "basic", "peer") else "full")
        board = np.zeros((len(s), 10, x.shape[1]), "f")
        board[q, v] = x
        # Represent holder and shooter separately, then pool the other players
        # on each side. A control permutes the two duelists with live allies.
        parts = [(u < 5)[:, None], h[:, None]]
        for role in (u, i):
            team = live & (np.arange(10) // 5 == role[:, None] // 5)
            other = team & (np.arange(10) != role[:, None])
            chosen = np.where(other.any(1), other.argmax(1), role) if mode == "swap" else role
            other = team & (np.arange(10) != chosen[:, None])
            individual = board[idx, chosen]
            # Skip role indicators in the swap control and all corresponding arms.
            aggregate = (board * other[:, :, None]).max(1)
            cols = [5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 26, 27, 28, 29]
            tail = [x.shape[1] - 28 + j for j in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 14, 15, 21, 22)]
            parts.extend([individual[:, 4:], other.sum(1)[:, None], aggregate[:, cols + tail]])
            if mode == "duel":
                parts[-1] *= 0
        return np.column_stack(parts).astype("f")

    return save, features


def fit(x, y, tr, te, seed, widths):
    torch.manual_seed(seed)
    n = len(tr)

    def layer(d, k):
        return torch.nn.Parameter(torch.randn(n, d, k, device="cuda") / np.sqrt(d))

    params = [layer(x.shape[1] + 1, 48), layer(48, y.shape[1]), layer(x.shape[1] + 1, y.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.005, weight_decay=1.0, fused=True)
    avg = [torch.zeros_like(p) for p in params]
    mu = tensor(np.stack([x[b].mean(0) for b in tr])[:, None])
    sd = tensor(np.stack([x[b].std(0) for b in tr])[:, None]).clamp_min(0.01)
    prior = tensor(np.stack([y[b].mean(0) for b in tr])[:, None]).clamp_min(1e-5).log()
    x, y = tensor(x), tensor(y)
    rng = np.random.default_rng(seed)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(b), (220, 128)) for b in tr]))

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-4, 4)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return (F.dropout(F.silu(z @ a), 0.35, training) @ b + z @ c + prior).split(widths, 2)

    for step, ix in enumerate(draw.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = run(ix, params, True)
        loss = -(torch.cat([p.log_softmax(2) for p in logits], 2) * y[ix]).sum() / 128
        loss.backward()
        opt.step()
        if step >= 110:
            with torch.no_grad():
                for p, w in zip(avg, params, strict=True):
                    p.add_(w / 110)
    with torch.no_grad():
        out = np.empty((len(y), y.shape[1]), "f")
        ids = tensor(np.stack([np.resize(np.flatnonzero(b), te.sum(1).max()) for b in te]))
        prob = torch.cat([p.softmax(2) for p in run(ids, avg, False)], 2).cpu().numpy()
        for b, p in zip(te, prob, strict=True):
            out[b] = p[: b.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, features = layout(z)
    s = a["s"]
    print(len(s), np.bincount(a["path"]), a["tie"].sum(), flush=True)
    targets = [
        np.eye(w, dtype="f")[a[k]] for k, w in zip(("path", "cell", "margin", "timing"), (8, 4, 11, 4), strict=True)
    ]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "basic", "still", "mute", "peer", "swap", "duel", "direct"):
            if split != "strict" and mode in ("peer", "swap", "basic"):
                continue
            blocks = targets[1:2] if mode == "direct" else targets
            x = features(mode)
            p = np.mean(
                [
                    fit(x, np.column_stack(blocks), tr[:, s], te[:, s], seed, [b.shape[1] for b in blocks])
                    for seed in (394, 395)
                ],
                0,
            )
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:8], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
