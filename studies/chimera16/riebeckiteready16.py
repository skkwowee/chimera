"""Riebeckite. Is the next shooter actually ready?

Append each player's exact active weapon, ammunition, change since
a quarter second earlier, attack delays and recoil proxies to every
living opposing pair in the Crocidolite grid. Clock difference uses
the same empirically scaled primary and switch offsets as Diaspore.
This cannot establish a legal shot, perception or a causal action.
All arms retain Crocidolite's public and spectator inputs.

Kit and Blank train the joint 61 paths with the same width. Stage
factorizes paths. Direct has no first-source supervision on lethal
outcomes. Stale advances the older timers by a quarter second while
holding the earlier items fixed. Peer rotates the extra state among
living teammates. Family, Timing, Load retain one block each. Drop
removes just the attack and recoil block. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from crocidolitefinish16 import (
    CACHE,
    SEEDS,
    bank,
    development,
    extras,
    fit,
    grid,
    groups,
    local,
    pack,
    read,
    targets,
    tensor,
    torch,
)
from diasporepool16 import FAMILIES
from riebeckitekit16 import FILE as KIT

FILE = CACHE / "riebeckiteready-kill-local.npz"
MAIN = ("kit", "blank", "stage", "direct")
TEST = ("stale", "peer", "family", "timing", "load", "drop")


def loadkit(z):
    with np.load(KIT) as f:
        for key in ("r", "tick", "killer", "dt"):
            np.testing.assert_array_equal(f[key], z[key])
        x = np.nan_to_num(f["x"])
        names = f["names"]
        code = f["code"]
    flags = np.stack([np.isin(names, g) for g in FAMILIES], 1)
    family = flags[code]
    changed = code[:, 0] != code[:, 1]
    live = z["state"][:, :, 5] > 0
    print("items", live.sum(), (live & changed).sum(), (live & family[:, 1].any(-1)).sum(), flush=True)
    return x, family, changed


def columns(z, kit, key):
    x, family, changed = kit
    age = 16 if key == "stale" else 0
    at = 0 if age else 1
    now = x[:, at]
    cat = family[:, at]
    gun = cat.any(-1)
    loaded = gun & (now[..., 8] > 0) & (now[..., 9] == 0)
    primary = now[..., 3] * 0.5 - now[..., 0] * 64
    swap = (now[..., 4] - now[..., 0]) * 64
    delay = (np.maximum(primary, swap) - age).clip(0, 128)
    recent = (64 * (now[..., 0] - now[..., 6]) + age).clip(0, 256)
    changed = changed if not age else np.zeros_like(changed)
    live = z["state"][:, :, 5] > 0
    load = np.stack(
        [
            loaded,
            gun,
            changed,
            changed & gun,
            changed & ~gun,
            loaded & (now[..., 8] <= 3),
            gun & (now[..., 8] <= 0),
            now[..., 8].clip(0, 40) / 40,
            now[..., 9] > 0,
        ],
        2,
    )
    clock = np.stack(
        [
            delay / 64,
            loaded * (delay > 2),
            loaded * (delay > 12),
            loaded * (delay > 32),
            loaded * np.exp(-delay / 8),
            (swap - age) > 0,
            now[..., 1].clip(0, 12) / 12,
            now[..., 2].clip(0, 1),
            now[..., 5].clip(0, 12) / 12,
            now[..., 7].clip(0, 1),
            gun * np.exp(-recent / 16),
            gun * (now[..., 1] > x[:, 0, :, 1]),
        ],
        2,
    )
    feature = []
    for name, v in (("family", cat), ("load", load), ("timing", clock)):
        use = key in ("kit", "stage", "direct", "peer", "stale", name) or (key == "drop" and name != "timing")
        feature.append(v if use else np.zeros_like(v))
    a = np.concatenate(feature, 2, dtype="f") * live[..., None]
    if key == "peer":
        ok = live.reshape(-1, 5)
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        donor = (np.arange(5) + 1 + ok[:, order].argmax(2)) % 5
        a = a.reshape(len(ok), 5, -1)[np.arange(len(ok))[:, None], donor].reshape(a.shape)
    assert np.isfinite(a).all()
    return a


def augment(z, b, key, kit):
    w = columns(z, kit, key)[np.arange(len(z["r"]))[:, None], local(z)]
    a = np.broadcast_to(w[:, :5, None], (*b["possible"].shape, w.shape[-1]))
    c = np.broadcast_to(w[:, None, 5:], a.shape)
    return np.concatenate([a, c], 3) * b["possible"][..., None]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    joint, _, _ = targets(z)
    actual = pack(joint)[:, :, :21]
    b = bank(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    kit = loadkit(z)
    original = grid(z, b, "flat", extra)
    for key in MAIN + TEST:
        block = augment(z, b, key, kit)
        x = tensor(np.concatenate([original, block], 3))
        method = key if key in ("stage", "direct") else "flat"
        y = tensor(actual if method == "direct" else joint)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te, method, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            if method != "direct":
                q = pack(q)
            p = q[:, :, :21]
            np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
            assert (p[:, :, :20].reshape(-1, 10, 2, 5, 2).sum((2, 4))[~mask] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            h = z["dt"] == 16
            cost = ((p - actual) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost[h].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
