"""Hemimorphite. Does aiming through blocked space predict extra deaths?

Exploratory follow-up to the unrestricted angle diagnostic. Retain
static visibility counts. Expose the angles to every living rival,
with or without line-gated signals. Reassign current aim among live
helpers, rewind aim eight ticks at current positions, hold earlier
location and aim, or suppress the aggregate sight counts. The model
sees hidden trajectories, so use only for spectator replay. No claim
that anyone could see through cover or knew where to aim. Every
outcome is a development-only loss before +128 from injury.
"""

import time
from hashlib import sha256

import numpy as np
from hemimorphiteother16 import (
    OUT,
    SEEDS,
    Loss,
    decode,
    development,
    fit,
    groups,
    objective,
    read,
    tensor,
    torch,
)
from hemimorphiteother16 import inputs as prior
from rhodonitecue16 import ID, degrees, load, rotate

FILE = OUT / "hemimorphiteangle-loss-local.npz"
MAIN = ("angle", "union", "wrong", "rewind")
TEST = ("past", "dry", "free", "both", "static_only")


def enrich(z):
    _, v = load()
    row = np.arange(len(z["r"]))[:, None]
    n = z["idx"]
    k = 2 + z["age"] // 8
    x = v["x"][n, k]
    old = v["x"][n, k - 1]
    live = x[:, :, 5] > 0
    duel = (z["j"][:, None] == ID) | (z["i"][:, None] == ID)
    outside = live & ~duel
    mine = z["j"][:, None] // 5 == ID // 5
    team = np.stack([mine, ~mine], 1) & outside[:, None]
    place = live[:, :, None] & live[:, None, :] & ((ID // 5)[:, None] != ID // 5)
    pace = np.linalg.norm(x[:, :, :2] - old[:, :, :2], axis=2)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    from scoroditebank16 import read as original

    g = original()
    order = np.argsort(g["order"].reshape(len(n), 10), axis=1)
    since = g["activity"].reshape(len(n), 10, -1)[row, order, 8]
    peer = np.where(outside, rotate(outside), ID)
    out = {}
    for key in ("angle", "wrong", "rewind"):
        q = x.copy()
        if key == "wrong":
            q[:, :, 3:5] = x[row, peer, 3:5]
        if key == "rewind":
            q[:, :, 3:5] = old[:, :, 3:5]
        clear = np.exp(-degrees(q) / 6) * place
        force = clear * (0.5 + 0.5 * ready[:, :, None]) * (1 + since[:, :, None])
        danger = force.max(1)
        answer = force.max(2)
        received = force * outside[:, None]
        pair = force * duel[:, None]
        hit = received * duel[:, :, None]
        attack = pair * outside[:, :, None]
        alt = (received * outside[:, :, None]).max(1)
        watch = (force * outside[:, :, None]).sum(1)[:, None] - force
        rescue = (force.transpose(0, 2, 1) * watch.clip(min=0)).max(2)
        exposed = (force.transpose(0, 2, 1) * (1 - clear)).max(2)
        focus = (attack * hit.transpose(0, 2, 1)).max(2)
        cols = [
            danger,
            answer,
            alt,
            hit.max(1),
            attack.max(2),
            rescue,
            exposed,
            focus,
            danger * (x[:, :, 5] < 30),
            danger * answer,
            danger * attack.max(2),
            danger * since,
            danger * (pace < 8),
            danger * np.minimum(pace, 36) / 36,
        ]
        out[key] = np.stack([(team * val[:, None]).max(2) for val in cols], -1)
    np.testing.assert_allclose(out["angle"], z["noeye"], atol=2.0e-6)
    z["angle"] = z["noeye"]
    z["rotate"] = out["wrong"]
    z["rewind"] = out["rewind"]


def inputs(z, k):
    angles = z["angle"]
    if k == "past":
        angles = angles[z["idx"]]
    if k == "wrong":
        angles = z["rotate"]
    if k == "rewind":
        angles = z["rewind"]
    if k in ("both", "union"):
        angles = np.concatenate([angles, z["now" if k == "both" else "full"]], -1)
    static = z["static"].copy()
    if k == "dry":
        static[..., -2:] = 0
    if k == "static_only":
        angles = 0 * angles
    return prior(z | dict(now=angles, static=static), "linked")


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    enrich(z)
    code = np.array([1, 2])
    c = (z["pair"] <= 128) @ code
    a = z["lost"] @ code
    label = np.eye(16)[4 * c + a].reshape(-1, 4, 4)
    y = tensor(label.astype("f"))
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {a: z[a] for a in ["r", "tick", "age", "idx"]}
    for k in MAIN + TEST:
        args = (*inputs(z, k), y)
        Loss.kind = k
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            assert not (cv[0] & cv[1]).any() and (cv[1].sum(0) == 1).all()
            start = time.monotonic()
            q = (
                torch.stack([fit(args, cv, "long", seed, Loss, objective, decode) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0
            np.testing.assert_allclose(q.sum(-1), 1, atol=1e-6)
            for j in range(2):
                assert not q[z["size"][:, j] == 1, :][:, :, [1 + j, 3]].any()
            if k in ("free", "product"):
                assert not np.diff(q, axis=1).any()
            digest.update(q.tobytes())
            cost = ((q[np.arange(len(c)), c] - label.sum(1)) ** 2).sum(1)
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                [round(float(cost[z["age"] == a].mean()), 6) for a in [0, 8, 16]],
                flush=True,
            )
            save[s + "_" + k] = np.rint(q * 65535).astype("u2")
    with np.load(OUT / "hemimorphiteother-loss-local.npz") as f:
        np.testing.assert_array_equal(save["strict_angle"], f["strict_noeye"])
    np.savez_compressed(FILE, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
