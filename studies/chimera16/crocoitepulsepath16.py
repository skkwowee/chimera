"""Joint support and exchange outcomes for surviving duels.
A teammate hit may precede a trade or occur independently.
Five disjoint duel outcomes x whether a teammate damaged the
shooter. Compare with binary heads on the same message network.
"""

import numpy as np
from crocoiteonsetloss16 import exchange
from crocoitepulsenet16 import ROOT, at, design, development, eligible, events, g, sample, tensor, timing, torch
from crocoiteroleclock16 import Race

FILE = ROOT / "crocoitepulsepath-support-local.npz"
STEPS = 260
BATCH = 64


def outcomes(z):
    use = eligible(z)
    s, v = timing(z)
    count = events(z)
    ally = (np.arange(10) // 5 == z["j"][:, None] // 5) & (np.arange(10) != z["j"][:, None]) & (at(z, 16)[:, :, 5] > 0)
    key = (100 * z["r"][:, None].astype(np.int64) + 10 * np.arange(10) + z["i"][:, None]) * 10**7 + z["t"][:, None]
    help_hit = ((count("pair", 16, 128, key) > 0) & ally).any(1)
    trade = (exchange(z)[0] & ally).any(1)
    duel = (s <= 128).astype(int) + 2 * (v <= 128)
    assert (duel[trade & use] == 3).all()
    return (np.where(trade, 4, duel) + 5 * help_hit)[use]


def table():
    v = np.arange(10)
    a = v % 5
    return np.column_stack([a == 2, v >= 5, a == 4, a >= 3, (a == 1) | (a >= 3), a >= 2, (a == 1) & (v >= 5)]).astype(
        "f"
    )


def fit(x, e, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    direct = mode == "direct"
    tab = tensor(table())
    net = Race(len(tr), x.shape[-1], e.shape[-1], 7 if direct else 10)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.6, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(f), (STEPS, BATCH)) for f in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = net(x[ix], e[ix])
        if direct:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, tab[y[ix]], reduction="sum") / (
                BATCH * 3
            )
        else:
            loss = -logits.log_softmax(2).gather(2, y[ix].unsqueeze(2)).sum() / BATCH
        loss.backward()
        opt.step()
        if step >= 130:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS - 130))
        out = np.zeros((len(y), 7), "f")
        for start in range(0, te.sum(1).max(), 96):
            ix = [np.flatnonzero(f)[start : start + 96] for f in te]
            ids = tensor(np.stack([np.resize(j, 96) for j in ix]))
            logits = net(x[ids], e[ids])
            p = logits.sigmoid() if direct else logits.softmax(2) @ tab
            for j, h in enumerate(ix):
                out[h] = p[j, : len(h)].cpu().numpy()
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    code = outcomes(z)
    y = tensor(code)
    make = design(z)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("full", "direct", "silent", "actor", "blind", "wrong", "flat", "stale", "nosignal"):
            if split != "strict" and mode not in ("full", "direct", "actor", "stale"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (34, 35)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + mode] = p
            print(split, mode, ((p - table()[code]) ** 2).mean(0).round(4), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
