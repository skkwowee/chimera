"""Enstatite. Can several opponents cover one player from different angles?

For each player i and opponent j, look for a second opponent k
facing i with gun ready in up to 8 ticks, 8 ticks into the future
and 24 ticks into the future. Use current and projected geometry,
frozen gaze, static walls and estimated smoke. No future observations.
Measure the angle j-i-k at the current tick. Compute soft maxima
over k other than j, including angular separation, readiness and
relative facing. A probe is an estimate, not perception.

Repeat the exact Exchange loss and budget in all arms. Blank
zeros all extra inputs, Narrow removes angular weighting, Alone
omits other opponents, Old freezes the new block at the first
reading. Peer uses another surviving teammate's added block.
Wrong changes projected motion in this block only. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from aegirinecover16 import local, readiness
from enstatiteexchange16 import CACHE, SEEDS, exchange, fit, inputs, setup, tensor, torch

FILE = CACHE / "enstatitefan-angle-local.npz"
MAIN = ("fan", "blank", "narrow")
TEST = ("alone", "old", "peer", "wrong")


def geometry(z):
    pos = z["state"][np.arange(len(z["r"]))[:, None], local(z), :3].astype("f")
    opposite = (np.arange(10) < 5)[:, None] * 5 + np.arange(5)
    vec = pos[:, opposite] - pos[:, :, None, :]
    vec /= np.linalg.norm(vec, axis=3, keepdims=True).clip(1)
    return (vec @ vec.transpose(0, 1, 3, 2)).clip(-1, 1)


def side(a, i, k):
    return np.concatenate([a[..., i], a[..., k].transpose(0, 2, 1)], 1)


def reverse(a):
    return np.concatenate([a[:, 5:].transpose(0, 2, 1), a[:, :5].transpose(0, 2, 1)], 1)


def field(z, b, kit, key):
    loaded, delay = readiness(z, kit, "kit")
    dot = geometry(z)
    angle = np.sqrt((1 - dot) * 0.5)
    if key == "narrow":
        angle = np.ones_like(angle)
    free = side(b["base"], 11, 37) == 0
    pose = side(b["base"], 19, 45)
    proj = b["wrong" if key == "wrong" else "fresh"]
    v = []
    for idx, dt in enumerate((0, 8, 24)):
        line = side(b["base"], 29, 55) if not dt else side(proj, idx + 1, idx + 7)
        view = side(b["base"], 27, 53) if not dt else side(proj, idx - 1, idx + 5)
        ready = loaded & (delay <= max(dt, 8))
        danger = reverse(ready[:, :, None] * free * line)
        risk = reverse((ready[:, :, None] & free) & (line >= np.exp(-45 / 12)))
        incoming = reverse(view)

        def best(x):
            return np.where(np.eye(5, dtype=bool), 0.0, x).max(3)

        other = best(danger[:, :, None, :])
        spread = best(danger[:, :, None, :] * angle)
        wide = best(risk[:, :, None, :] * angle)
        second = best(incoming[:, :, None, :] * angle)
        own = pose * free
        v.extend([danger, risk, incoming, danger * own, ready[:, :, None] * line])
        support = [
            other,
            spread,
            wide,
            second,
            other * danger,
            wide * risk,
            spread * own,
            best((danger * own)[:, :, None, :] * angle),
            best((risk * own)[:, :, None, :] * angle) * danger,
        ]
        if key == "alone":
            support = [np.zeros_like(other)] * len(support)
        v.extend(support)
    a = np.stack(v, 3).astype("f")
    if key == "old":
        a = a[z["anchor"]]
    if key == "blank":
        a *= 0
    if key == "peer":
        ok = (z["state"][np.arange(len(a))[:, None], local(z), 5] > 0).reshape(-1, 5)
        idx = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        donor = (np.arange(5) + ok[:, idx].argmax(2) + 1) % 5
        a = a.reshape(len(ok), 5, 5, -1)[np.arange(len(ok))[:, None], donor].reshape(a.shape)
    pair = np.concatenate([a[:, :5], a[:, 5:].transpose(0, 2, 1, 3)], 3)
    assert np.isfinite(pair).all()
    return pair * b["possible"][..., None]


def run():
    begin = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    y = exchange(z)[0]
    live = tensor(mask)
    target = tensor(y)
    digest = sha256()
    original = inputs(z, b, kit)
    for key in MAIN + TEST:
        x = torch.cat([original, tensor(field(z, b, kit, key))], 3)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = (
                torch.stack([fit(x, live, target, tr, te & m[None], seed, "flat") for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(q.sum((2, 3)), 1, atol=2e-6)
            for p in (q.sum(2), q.sum(3)):
                assert (p[:, :, :5][~mask[m]] < 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            print(s, key, round(time.monotonic() - begin, 2), ((q - y[m]) ** 2).sum((1, 2, 3)).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - begin, 2))


if __name__ == "__main__":
    run()
