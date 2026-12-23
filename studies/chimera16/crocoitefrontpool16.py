"""Shared slot encoder. Predict each player's fate and pool team
representations to model the casualty sign without assuming independence."""

import numpy as np
from crocoitefrontten16 import ROOT, build, development, g, sample, torch
from crocoiterescuenet16 import F, tensor

FILE = ROOT / "crocoitefrontpool-teams-local.npz"


def train(x, live, y, board, tr, te, seed, aux):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[-1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 24), layer(24, 10), layer(d, 10), layer(49, board.shape[1])]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    vec = [x[t][live[t]] for t in tr]
    mu = tensor(np.stack([v.mean(0) for v in vec])[:, None, None])
    sd = tensor(np.stack([v.std(0) for v in vec])[:, None, None]).clamp_min(0.01)
    prior = (
        tensor(np.stack([v.mean(0) for v in [y[t][live[t]] for t in tr]])[:, None, None]).clamp(0.0001, 0.9999).logit()
    )
    bias = tensor(np.stack([board[t].mean(0) for t in tr])[:, None]).clamp(0.0001, 0.9999).logit()
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (240, 72)) for t in tr]))
    x = tensor(x)
    live = tensor(live.astype("f"))
    y = tensor(y)
    board = tensor(board)

    def run(ix, pars, training):
        a, b, c, f = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5).flatten(1, 2)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        h = F.dropout(F.silu(z @ a), 0.3, training)
        slot = (h @ b + z @ c).reshape(n, -1, 10, 10) + prior
        h = h.reshape(n, -1, 10, 24) * live[ix][:, :, :, None]
        team = torch.cat([h[:, :, :5].sum(2), h[:, :, 5:].sum(2), torch.ones_like(h[:, :, 0, :1])], 2)
        return slot, team @ f + bias

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        slot, team = run(ix, params, True)
        loss = F.binary_cross_entropy_with_logits(team, board[ix], reduction="sum")
        if aux:
            loss = (
                loss
                + 0.3
                * (F.binary_cross_entropy_with_logits(slot, y[ix], reduction="none") * live[ix][:, :, :, None]).sum()
            )
        (loss / 72).backward()
        opt.step()
        if step >= 120:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 120)
    with torch.no_grad():
        outs = np.zeros((len(live), 10), "f")
        boards = np.zeros((len(live), board.shape[1]), "f")
        for start in range(0, te.sum(1).max(), 256):
            ix = tensor(np.stack([np.resize(np.flatnonzero(t), start + 256)[start:] for t in te]))
            slot, team = run(ix, avg, False)
            slot = (slot[:, :, :, 0].sigmoid() * live[ix]).cpu().numpy()
            team = team.sigmoid().cpu().numpy()
            for k, t in enumerate(te):
                ids = np.flatnonzero(t)[start : start + 256]
                outs[ids] = slot[k, : len(ids)]
                boards[ids] = team[k, : len(ids)]
        return outs, boards


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    s, q, w, live = [a[k] for k in ("s", "q", "w", "live")]
    y = np.zeros((len(s), 10, 10), "f")
    y[q, w] = a["y"]
    dead = y[:, :, 0]
    delta = dead[:, 5:].sum(1) - dead[:, :5].sum(1)
    cell = (dead[:, :5].sum(1) > 0).astype(int) + 2 * (dead[:, 5:].sum(1) > 0)
    win = d.win.to_numpy()[z["r"][s]]
    board = np.c_[np.eye(3)[np.sign(delta).astype(int) + 1], np.eye(4)[cell], win].astype("f")
    bank = dict(s=s, live=live, board=board, dead=dead)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "plain", "reverse"):
            if split != "strict" and mode == "reverse":
                continue
            mat = make(mode)
            x = np.zeros((len(s), 10, mat.shape[1]), "f")
            x[q, w] = mat
            out, pred = train(x, live, y, board, tr[:, s], te[:, s], 442, mode != "plain")
            bank[split + "_" + mode] = np.c_[pred, out]
            print(split, mode, pred.mean(0)[:3], flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
