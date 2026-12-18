"""Each live player's first firearm interaction, with one shared score per directed edge."""

import numpy as np
import torch
from competition16 import degrees
from firstrike16 import I, J, design
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index

EDGES = np.stack([np.r_[np.where(k == I)[0], np.where(k == J)[0]] for k in range(10)])


def targets():
    t = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, I, J, 0][:, EDGES]
    t = np.where((t > 0) & (t <= 128), t, 999)
    best = t.min(2, keepdims=True)
    hit = np.concatenate([(t == best) & (best < 999), best == 999], 2)
    return (hit / hit.sum(2, keepdims=True)).astype("f")


def features(h):
    valid, _ = design(h)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    near = np.exp(-np.linalg.norm(x[:, I, :3] - x[:, J, :3], axis=2) / 800)
    view = np.load(OUT / "pastview-local.npz")["possible"]
    aim = np.exp(-degrees(x) / 15)
    ray = np.load(OUT / "cueshift-local.npz")
    projected = np.zeros_like(aim)
    projected[ray["r"], ray["i"], ray["j"]] = ray["rays"][:, 3]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    speed = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=2) / 125
    shots = np.load(OUT / "fireclock-local.npz")
    age = shots["age"]
    fire = np.where(age >= 0, np.exp(-age / 24), 0)
    steps = np.load(OUT / "demosound-local.npz")["events"][:, -1, :, 1]

    def player(i):
        return np.dstack(
            [
                x[:, i, 5] / 100,
                x[:, i, 7] / 5000,
                kind[:, i] >= 4,
                reload[:, i] > 0,
                ammo[:, i].clip(0, 30) / 30,
                speed[:, i],
                fire[:, i],
                shots["counts"][:, -1, i] / 6,
            ]
        )

    def pair(i, j):
        a = aim[:, i, j]
        p = projected[:, i, j]
        v = view[:, -1, i, j]
        return np.dstack([a, a**3, v, v * a, p, p * a, view[:, -2, i, j], a * near, v * near, v * fire[:, i]])

    base = np.dstack([np.ones_like(near), near, near**2, x[:, I, 13], player(I), player(J), pair(I, J), pair(J, I)])
    peer = peer_index(live)
    row = np.arange(len(h))[:, None]

    def cues(i, j, swap=False):
        e = steps[row, peer[:, j] if swap else j]
        lag = e[..., 1:2] / 32
        loc = x[:, i, :3] * (1 - lag) + h[:, -2, i, :3] * lag
        reach = (e[..., 0] > 0) & (np.linalg.norm(loc - e[..., 3:], axis=2) <= e[..., 2])
        a = aim[:, i, j]
        return np.dstack([reach, reach * a, reach * projected[:, i, j], reach * ~view[:, -1, i, j]])

    def helpfields(i, j, swap=False):
        # Other teammates of i covering j. Reassign j keeping the same teammate pool.
        target = peer[:, j] if swap else j
        out = []
        for a, b in [(i, target), (target, i)]:
            for z in [aim * view[:, -1], aim * projected]:
                if a is i:
                    total = (z * live[:, :, None]).reshape(len(h), 2, 5, 10).sum(2)[row, i // 5, target]
                else:
                    total = (z * live[:, None, :]).reshape(len(h), 10, 2, 5).sum(3)[row, target, i // 5]
                other = (total - z[row, a, b]).clip(0, 1)
                out.extend([other, other * aim[:, i, j]])
        return np.dstack(out)

    blocks = dict(
        base=base,
        cover=np.dstack([helpfields(I, J), helpfields(J, I)]),
        wrong=np.dstack([helpfields(I, J, True), helpfields(J, I, True)]),
        sound=np.dstack([cues(I, J), cues(J, I)]),
        fake=np.dstack([cues(I, J, True), cues(J, I, True)]),
    )
    models = dict(pair=[], swap=["wrong"], cover=["cover"], sound=["cover", "sound"], fake=["cover", "fake"])
    mask = np.stack(
        [
            np.concatenate([np.full(v.shape[2], k == "base" or k in keys) for k, v in blocks.items()])
            for keys in models.values()
        ]
    )
    return valid, np.dstack(list(blocks.values())).astype("f"), list(models), mask.astype("f")


def train(x, valid, y, mask, tr, te):
    z = x[tr]
    target = y[tr, None]
    ok = valid[tr]
    edges = torch.as_tensor(EDGES, device=x.device)
    beta = torch.zeros_like(mask)
    beta[:, 0] = -5
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=75, line_search_fn="strong_wolfe")

    def logits(v, m):
        f = (v @ (beta * mask).T).transpose(1, 2).masked_fill(~m[:, None], -100)
        return torch.nn.functional.pad(f[:, :, edges], (0, 1))

    def closure():
        opt.zero_grad()
        loss = -(logits(z, ok).log_softmax(3) * target).sum() / (10 * len(tr)) + 0.00001 * beta[:, 1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(x[te], valid[te]).softmax(3).cpu().numpy()


def main(build=features, profile="mutual"):
    torch.set_num_threads(2)
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, x, keys, mask = build(h)
    y = targets()
    assert not y[:, :, :10][~valid[:, EDGES]].any()
    a, b, c, m = [torch.as_tensor(v, device="cuda") for v in (x, valid, y, mask)]
    for split in ("teams", "maps"):
        out = np.full((n, len(keys), 10, 11), np.nan, dtype="f")
        for fold, name, tr, te in folds(d, split == "maps"):
            if len(te):
                out[te] = train(a, b, c, m, tr.copy(), te.copy())
                print(split, fold, name, flush=True)
        np.testing.assert_allclose(out.sum(3), 1, atol=1e-6)
        np.savez(OUT / f"{profile}-{split}-local.npz", **{k: out[:, i] for i, k in enumerate(keys)})


if __name__ == "__main__":
    main()
