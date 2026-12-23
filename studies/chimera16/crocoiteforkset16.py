"""Pool shared player embeddings by side relative to the killer.
Train a board path with optional per-player supervision from +96 only."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitefeedten16 import build
from crocoiteforknet16 import ROOT, F, development, features, g, labels, sample, tensor, torch

FILE = ROOT / "crocoiteforkset-players-local.npz"


def matrices(z, a):
    b, make = build(z)
    s = a["s"]
    q, w = b["q"], b["w"]
    np.testing.assert_array_equal(np.unique(q), s)
    r = np.searchsorted(s, q)
    live = b["live"][s]
    p = b["p"][s]
    same = p[:, None] // 5 == np.arange(10) // 5
    mask = np.stack([same & live, ~same & live], axis=2)

    def fill(values):
        out = np.zeros((*live.shape, values.shape[1]), "f")
        out[r, w] = values
        return out

    def design(mode):
        emb = fill(make(mode if mode in ("mute", "static", "reverse") else "full"))
        if mode == "wrong":
            donor = rotate(live)
            # Shift state and cue channels together, leaving spatial evidence fixed.
            other = emb[np.arange(len(s))[:, None], donor]
            emb[:, :, 1:10] = other[:, :, 1:10]
            emb[:, :, 42:50] = other[:, :, 42:50]
        return emb

    return mask, fill(b["y"]), design


def fit(x, a, tr, te, seed, mode, mask, player, aux):
    torch.manual_seed(seed)
    n = len(tr)
    k = 32
    d = x.shape[1] + 1
    width = 16

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [
        layer(d, 32),
        layer(32, k),
        layer(d, k),
        layer(player.shape[2] + 1, width),
        layer(width * 2, 32),
        layer(width, aux.shape[2]),
    ]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (320, 128)) for t in tr]))
    live = mask.any(2)
    mu = tensor(np.stack([x[t].mean(0) for t in tr])[:, None])
    sd = tensor(np.stack([x[t].std(0) for t in tr])[:, None]).clamp_min(0.01)
    scale = tensor(np.stack([player[t][live[t]].std(0) for t in tr])[:, None]).clamp_min(0.01)
    center = tensor(np.stack([player[t][live[t]].mean(0) for t in tr])[:, None])
    prior_aux = tensor(np.stack([aux[t][live[t]].mean(0) for t in tr])[:, None]).clamp(0.0001, 0.9999).logit()
    groups = [6, 3, 3, 3, 3, 8, 6]
    branch = np.where(a["path"] == 7, 5, np.where(a["side"] == 0, 0, 2 * a["side"] - (a["lag"] <= 32)))
    labels = [branch] + [a["second"]] * 4 + [a["path"], a["first"]]
    y = tensor(np.column_stack(labels).astype(np.int64))
    prior = []
    for j, (label, size) in enumerate(zip(labels, groups, strict=True)):
        sel = branch == j if 1 <= j <= 4 else branch >= 0
        prior.append(np.stack([np.bincount(label[t & sel], minlength=size) + 1 for t in tr]))
    bias = tensor(np.log(np.column_stack(prior))[:, None])
    x = tensor(x)

    player = tensor(player)
    mask = tensor(mask.astype("f"))
    aux = tensor(aux)

    def run(ix, pars, training):
        w, u, v, e, c, b = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        raw = ((player[ix].flatten(1, 2) - center) / scale).clamp(-5, 5)
        raw = torch.cat([raw, torch.ones_like(raw[:, :, :1])], 2)
        h = F.silu(raw @ e)
        sides = mask[ix].transpose(2, 3)
        pooled = (sides @ h.reshape(n, -1, 10, width)).flatten(2) / 2
        joint = z @ w + (pooled @ c) * (mode != "board")
        out = F.dropout(F.silu(joint), 0.3, training) @ u + z @ v + bias
        return out.split(groups, dim=2), h @ b + prior_aux

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        outs, slot = run(ix, params, True)
        truth = y[ix].flatten(0, 1)
        loss = 0
        for j, out in enumerate(outs):
            term = F.cross_entropy(out.flatten(0, 1), truth[:, j], reduction="none")
            if 1 <= j <= 4:
                term = term * (truth[:, 0] == j)
            loss = loss + term.sum() * (0.35 if j in (5, 6) else 1.0)
        if mode not in ("board", "solo"):
            err = F.binary_cross_entropy_with_logits(slot, aux[ix].flatten(1, 2), reduction="none")
            loss = loss + 0.09 * (err * mask[ix].sum(3).reshape(n, -1, 1)).sum()
        (loss / 128).backward()
        opt.step()
        if step >= 160:
            with torch.no_grad():
                for w, v in zip(avg, params, strict=True):
                    w.add_(v / 160)
    with torch.no_grad():
        pred = np.zeros((len(x), k), "f")
        for start in range(0, te.sum(1).max(), 256):
            ids = tensor(np.stack([np.resize(np.flatnonzero(t), start + 256)[start:] for t in te]))
            prob = torch.cat([v.softmax(2) for v in run(ids, avg, False)[0]], 2).cpu().numpy()
            for use, v in zip(te, prob, strict=True):
                which = np.flatnonzero(use)[start : start + 256]
                pred[which] = v[: len(which)]
    return pred


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = labels(z, 256)
    s = a["s"]
    make = features(z, s)
    mask, aux, design = matrices(z, a)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "board", "solo", "wrong", "mute", "static", "reverse"):
            if split != "strict" and mode in ("mute", "reverse"):
                continue
            a[split + "_" + mode] = fit(
                make(mode).astype("f"), a, tr[:, s], te[:, s], 853, mode, mask, design(mode), aux
            )
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
