"""Ramsdellite. Can we distinguish an ongoing spray from a new response?

Augment the same competing time network with 2 s of strictly prefix
fire rhythm, footsteps, outgoing/incoming damage, and pose change
since the first reading. Compare a matched-width blank, anchor
history, another rival's cues, and shots, movement or hurt alone.
Existing inputs including coarse shot recency persist in every arm.
Wrong binds to the next living rival cyclically, self if alone.
Development spectator experiment. No claim that a cue was heard.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitebank16 import window
from ramsdellitetime16 import (
    CACHE,
    OUT,
    SEEDS,
    development,
    features,
    fit,
    groups,
    next_events,
    read,
    tensor,
    torch,
    truth,
)

FILE = CACHE / "ramsdellitepulse-rhythm-local.npz"
MAIN = ("rhythm", "blank", "spray")
TEST = ("wrong", "lag", "pose", "wound", "step")


def histories(z):
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"] - 128, 128)
    _, t, i, j, gun, kind, hp = e.T
    lag = z["tick"][a] - t
    assert (lag >= 0).all() and (lag < 128).all()
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    damage = (kind == 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (hp > 0)
    foot = (kind == 3) & (i >= 0)
    n = len(z["r"])

    def count(ok, b, weight):
        v = np.zeros((n, 10), "f")
        np.add.at(v, (a[ok], b[ok]), weight[ok])
        return v

    def delays(ok, b):
        v = np.full((n, 10), 999)
        np.minimum.at(v, (a[ok], b[ok]), lag[ok])
        return v

    r = delays(fire, i)
    last = delays(fire & (lag > r[a, i.clip(0)]), i)
    gap = last - r
    fast = (last < 999) & (gap <= 10)
    burst = count(fire, i, lag < 18)
    shot = [
        r < 3,
        (r >= 3) & (r < 7),
        (r >= 7) & (r < 12),
        (r >= 12) & (r < 20),
        burst / 3,
        count(fire, i, lag < 48) / 6,
        fast * (r < 10),
        (r < 10) & (last >= 40),
        fast * np.exp(-abs(r - gap) / 3),
        count(fire, i, lag < z["age"][a]) / 3,
    ]
    wound = [count(damage, b, np.exp(-lag / c) * hp / 60) for b in [i, j] for c in [6, 32]]
    step = [count(foot, i, np.exp(-lag / c)) for c in [8, 40]]
    return [np.stack(w, 2).astype("f") for w in [shot, wound, step]]


def blocks(z):
    row = np.arange(len(z["r"]))[:, None]
    f = np.arange(5) + 5 * (z["killer"][:, None] < 5)
    k = np.broadcast_to(z["killer"][:, None], f.shape)

    def both(x):
        return np.concatenate([x[row, f], x[row, k]], 2)

    shot, wound, step = map(both, histories(z))
    x = z["state"]
    a = z["anchor"]
    da = np.abs((x[:, :, 3:5] - x[a, :, 3:5] + 180) % 360 - 180)
    shift = np.linalg.norm(x[:, :, :3] - x[a, :, :3], axis=2)
    pose = both(np.stack([da[:, :, 0] / 35, da[:, :, 1] / 15, shift / 80], 2))
    b = z["base"]
    change = b[:, :, [22, 24, 25, 27, 41, 43, 44, 46]] - b[a][:, :, [22, 24, 25, 27, 41, 43, 44, 46]]
    return dict(spray=shot, wound=wound, step=step, pose=np.concatenate([pose, change], 2))


def augment(z, extra, key):
    v = np.concatenate([x if key in ("rhythm", "lag", "wrong", k) else np.zeros_like(x) for k, x in extra.items()], 2)
    if key == "lag":
        v = v[z["anchor"]]
    if key == "wrong":
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        other = (np.arange(5) + 1 + z["live"][:, order].argmax(2)) % 5
        v = v[np.arange(len(other))[:, None], other]
    assert np.isfinite(v).all()
    return np.concatenate([features(z, "period"), z["live"][:, :, None] * v.clip(-3, 3)], 2).astype("f")


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    target = truth(next_events(z))
    span = ((96 - z["age"][:, None]) / 16 - np.arange(6)).clip(0, 1)
    assert (target[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 3))[span == 0] == 0).all()
    weights = tensor(np.where(span > 0, np.log(span.clip(0.001)), -90.0).astype("f"))
    y = tensor(target)
    live = tensor(z["live"])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = blocks(z)
    for key in MAIN + TEST:
        x = tensor(augment(z, extra, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            a = tr if key != "early" else tr & (z["dt"] == 0)
            q = torch.stack([fit(x, live, weights, y, a, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            slots = q[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 2))
            assert (slots[~z["live"]] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q if key != "trade" else q[:, 2:3].copy()
            cost = ((q - target) ** 2).sum(2)
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(0), flush=True)
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
