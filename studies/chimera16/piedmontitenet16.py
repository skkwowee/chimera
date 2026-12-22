"""Piedmontite. Train with an explicit time budget for a gunfight.

Use deterministic log-odds offsets in both training and forecasting.
For half-second shots and hits use the remaining fraction of the
window, with a floor for exceptions. For opening killer odds use a
decaying prior with half a second as its time constant. Renormalize
the shooter distribution and transmit the change in total mass to
the victim log odds with the existing 0.35 mixture weight. The
network can learn departures from either prior. Return hazards
stay conditional on the chosen pair. All model inputs end at the
pause. Development only, spectator information.
"""

import time

import numpy as np
import torch
from axinitepair16 import J
from clinozoisitenet16 import indices
from zoisitenet16 import OUT, SEEDS, SPLITS, align, cause, fit, inputs, load, response, save, targets, tensor

MAIN = ("budget",)
TEST = ("ready", "instant", "longer", "rotate", "aging", "cross", "mute", "fraction")


def path(s, k):
    return OUT / f"piedmontitenet-{s}-{k}-local.npz"


def offsets(z, old, k):
    state = old if k == "aging" else z
    wait = state["wait"]
    loaded = state["loaded"]
    changed = state["gun"] != old["gun"]
    short = np.maximum(1 - wait / 32, 0.001)
    short = np.where(loaded, short, 0.008)
    short = np.where(changed, 0.001, short)
    long = np.maximum(1 - wait / 128, 0.05) if k == "fraction" else np.exp(-wait / 32)
    long = np.where(loaded, long, 0.075)
    if k == "rotate":
        ix = (np.arange(len(wait))[:, None], indices(z["ten_live"]))
        short, long = short[ix], long[ix]
    if k == "ready":
        return None
    delta = np.zeros((*wait.shape, 24), "f")
    if k != "longer":
        delta[:, :, [3, 5]] = np.log(short)[..., None]
    rival = np.zeros((*wait.shape, 6), "f")
    rival[:, :, :5] = np.log(long[:, J])
    assert np.isfinite(delta).all() and np.isfinite(rival).all()
    adj = tensor(delta)
    shift = tensor(rival)

    def transform(i, roles, value, first, later, pred, choice, reply):
        if k != "instant":
            edge = choice + shift[i]
            mass = edge.logsumexp(-1, keepdim=True)
            choice = edge - mass
            risk = first[..., :10] + 0.35 * mass.squeeze(-1)
            first = torch.cat([risk, first[..., 10:]], -1).log_softmax(-1)
        return roles + adj[i], value, first, later, pred, choice, reply

    return transform


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    z.update(align(z))
    old = align(z, True)
    m = np.ones(len(z["r"]), dtype=bool)
    args = (
        tensor(z["valid"]),
        tensor(z["edge_y"].astype("f")),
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
            x, rel = inputs(z, dict(cross="cover", mute="silent").get(key, "ready"))
            adjust = offsets(z, old, key)
            p = torch.stack([fit(x, rel, *args, split, "ready", seed, adjust) for seed in SEEDS]).cpu().numpy()
            assert np.isfinite(p).all() and p.shape == (len(SEEDS), m.sum(), 672)
            np.testing.assert_allclose(p[:, :, :11].sum(2), 1.0, atol=2.0e-6)
            assert not p[:, :, :10][:, ~z["ten_live"][m]].any()
            save(z, path(s, key), p, s == "strict" and key in MAIN + ("ready", "cross"))
            print(s, key, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run()
