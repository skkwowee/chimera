"""Joint five-edge race against no unique contact. An auxiliary kill and
damage loss shares representations without using actual targets as inputs."""

import numpy as np
from crocoiteonairpair16 import at
from crocoiterouteedge16 import FILE as EDGE
from crocoiteroutenet16 import ROOT, F, development, g, prepare, sample, tensor, torch

FILE = ROOT / "crocoiteroutejoint-race-local.npz"


def fit(x, valid, y, labels, tr, te, seed, aux):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[2] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 24), layer(24, labels.shape[2]), layer(d, labels.shape[2])]
    opt = torch.optim.AdamW(params, lr=0.01, weight_decay=0.75, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    # Accumulate fold moments without duplicating every training array.
    sel = tr.astype("f")
    size = sel @ valid.sum(1).astype("f")
    total = (x * valid[:, :, None]).sum(1)
    second = (x**2 * valid[:, :, None]).sum(1)
    mean = sel @ total / size[:, None]
    mu = tensor(mean[:, None, None])
    sd = tensor(np.sqrt((sel @ second / size[:, None] - mean**2).clip(0.001))[:, None, None])
    prior = tensor((sel @ labels.sum(1) / size[:, None])[:, None, None]).clamp(0.0001, 0.9999).logit()
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (300, 128)) for t in tr]))
    x = tensor(x)
    mask = tensor(valid)
    y = tensor(y.clip(max=5).astype(np.int64))
    labels = tensor(labels)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5).flatten(1, 2)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        h = F.dropout(F.silu(z @ a), 0.3, training)
        out = (h @ b + z @ c).reshape(n, -1, 5, b.shape[2]) + prior
        logits = out[:, :, :, 0].masked_fill(~mask[ix], -1e4)
        return torch.cat([logits, torch.zeros_like(logits[:, :, :1])], 2), out[:, :, :, 1:]

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits, heads = run(ix, params, True)
        loss = F.cross_entropy(logits.flatten(0, 1), y[ix].flatten(), reduction="sum")
        if aux:
            loss = (
                loss
                + 0.3
                * (
                    F.binary_cross_entropy_with_logits(heads, labels[ix][:, :, :, 1:], reduction="none")
                    * mask[ix][:, :, :, None]
                ).sum()
            )
        (loss / 128).backward()
        opt.step()
        if step >= 150:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 150)
    with torch.no_grad():
        out = np.zeros((len(valid), 6), "f")
        for start in range(0, te.sum(1).max(), 512):
            ix = tensor(np.stack([np.resize(np.flatnonzero(t), start + 512)[start:] for t in te]))
            pred = run(ix, avg, False)[0].softmax(2).cpu().numpy()
            for k, t in enumerate(te):
                ids = np.flatnonzero(t)[start : start + 512]
                out[ids] = pred[k, : len(ids)]
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-5)
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = prepare(z)
    q, w, valid, y = [a[k] for k in ("q", "w", "valid", "target")]
    s = a["s"][q]
    with np.load(EDGE) as b:
        labels = np.zeros((*valid.shape, b["y"].shape[1]), "f")
        labels[b["ix"], b["k"]] = b["y"]
        np.testing.assert_array_equal(labels[:, :, 0].sum(1), y < 5)
    x = at(z, 32)[s, w]
    pulse = np.c_[x[:, 5:8], x[:, 8].clip(0, 30), x[:, 9:12], x[:, 14] > 0, a["outside"], a["screened"]]
    bank = dict(s=s, w=w, target=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "direct", "none", "mute", "simple", "reverse"):
            if split != "strict" and mode in ("mute", "simple", "reverse"):
                continue
            features = np.concatenate(
                [
                    make(mode),
                    np.broadcast_to(pulse[:, None, :] * float(mode != "simple"), (*valid.shape, pulse.shape[1])),
                ],
                2,
            ).astype("f")
            pred = fit(features, valid, y, labels, tr[:, s], te[:, s], 670, mode != "direct")
            bank[split + "_" + mode] = pred
            print(split, mode, pred[:, 5].mean(), flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
