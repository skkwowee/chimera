"""Piedmontite. Predict each player's next short burst and its victim.

Fast damage is a competing outcome over the first opposing player
hit within 32 ticks. Split simultaneous first hits evenly. Keep the
two-second graph tasks, assigned killers and surviving trades. Compare
independent binary targets to a joint model that factors each fast
hit into firing, doing damage given a shot, and a softmax over live
rivals. A small probability floor allows damage with no logged shot.
All variants retain the time offsets. The objective uses marginal
binary log scores throughout. Development spectator use only.
"""

import io
import time

import numpy as np
import torch
from piedmontitenet16 import (
    OUT,
    SEEDS,
    SPLITS,
    align,
    cause,
    fit,
    inputs,
    load,
    offsets,
    response,
    save,
    targets,
    tensor,
)

MAIN = ("focus", "free")
TEST = ("target", "static", "mirror", "sound", "helper")


def path(s, k):
    return OUT / f"piedmontitefocus-{s}-{k}-local.npz"


def truth(z):
    t = z["damage"]
    tied = (t == t.min(2, keepdims=True)) & (t <= 32)
    first = tied / tied.sum(2, keepdims=True).clip(1)
    np.testing.assert_array_equal(first.sum(2), z["ten_y"][:, :, 5])
    assert not first[~z["valid"]].any()
    return first


def train(z, old, x, rel, args, split, key, seed):
    seen = []
    valid = args[0]
    shift = offsets(z, old, "budget")

    def transform(i, *out):
        roles, value, first, later, pred, choice, reply = shift(i, *out)
        v = valid[i]
        ranking = pred[..., 0].masked_fill(~v, -1e4)
        if key == "free":
            edge = ranking.sigmoid()
        else:
            total = roles[..., 5].sigmoid()
            if key != "target":
                chance = roles[..., 3].sigmoid()
                total = (0.001 + 0.999 * chance) * (out[0][..., 5] + 1.5).sigmoid()
                logit = torch.logit(total, eps=1e-7)
                roles = torch.cat([roles[..., :5], logit[..., None], roles[..., 6:]], -1)
            edge = total[..., None] * ranking.softmax(-1) * v
            pred = torch.cat([torch.logit(edge, eps=1e-7)[..., None], pred[..., 1:]], -1)
        if not torch.is_grad_enabled():
            seen.append((i, edge))
        return roles, value, first, later, pred, choice, reply

    p = fit(x, rel, *args, split, "ready", seed, transform)
    # Padded eval batches repeat held indices. Keep their first instance.
    ids = torch.cat([i for i, _ in seen], 1).cpu().numpy().ravel()
    unique, idx = np.unique(ids, return_index=True)
    np.testing.assert_array_equal(unique, np.flatnonzero(split[1].any(0)))
    q = torch.cat([a for _, a in seen], 1).reshape(-1, 10, 5)[tensor(idx)]
    if key != "free":
        total = p[:, 112:352].reshape(-1, 10, 24)[:, :, 5]
        torch.testing.assert_close(q.sum(2) * args[3], total * args[3], atol=2e-6, rtol=0)
    return torch.cat([p, q.flatten(1)], 1)


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    z.update(align(z))
    old = align(z, True)
    m = np.ones(len(z["r"]), dtype=bool)
    edge = z["edge_y"].astype("f")
    edge[..., 0] = truth(z)
    args = (
        tensor(z["valid"]),
        tensor(edge),
        tensor(z["graph"]),
        tensor(z["ten_live"]),
        tensor(np.arange(10)[None, :] // 5 == z["side"][:, None]),
        tensor(np.concatenate([z["ten_y"], z["go"]], 2).astype("f")),
        tensor(z["win"].astype("f")),
        tensor(targets(z)),
        tensor(cause(z)),
        tensor(response(z)),
    )
    for s, choices in [(s, MAIN) for s in SPLITS] + [("strict", TEST)]:
        te = z["test_" + s] & m
        valid = te.any(1)
        for key in choices:
            start = time.monotonic()
            tr = z["train_" + s]
            split = tr[valid], te[valid]
            state = (
                dict(z, fresh=z["here"]) if key == "static" else dict(z, fresh=z["reverse"]) if key == "mirror" else z
            )
            x, rel = inputs(state, dict(helper="cover", sound="silent").get(key, "ready"))
            p = torch.stack([train(z, old, x, rel, args, split, key, seed) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 722)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            buff = io.BytesIO()
            save(z, buff, p[:, :, :672], s == "strict" and key in MAIN)
            buff.seek(0)
            with np.load(buff) as f:
                np.savez(path(s, key), **dict(f), target=p[:, :, 672:].mean(0).reshape(-1, 10, 5))
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
