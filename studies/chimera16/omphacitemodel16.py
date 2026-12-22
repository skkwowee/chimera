"""Omphacite. Is an opponent already settled on the target?

Use Augite's 86 gun injury and retaliation paths, exact training
schedule, shared pair features and same action deadline. Add
low-dimensional residual terms for whether an attacker has a clear,
close-to-center target now and how much ground the crosshair covers
per degree at that range. Compare against a fixed cone without
range scaling. Then ask about the previous quarter second, slowing,
return aim, current gun timing, cue histories and teammates aiming
at the same opponent. Methods change only the added block. Current
angle is to the best clear one of four probes under frozen geometry
and estimated smoke. The earlier contact uses the archived head or
chest test and an earlier facing estimate. No claim of perception,
accurate bullet trajectory or intent. Development spectator only.
"""

import time
from hashlib import sha256

import numpy as np
from jadeitepress16 import (
    CACHE,
    SEEDS,
    check,
    collect,
    fit,
    inputs,
    local,
    readiness,
    reverse,
    setup,
    side,
    tensor,
    torch,
    truth,
)

FILE = CACHE / "omphacitemodel-path-local.npz"
MAIN = ("focus", "angle", "response")
TEST = ("peer", "lag", "motion", "mute", "pool")


def signals(z, b, kit, key):
    a = b["base"]

    def take(i):
        return side(a, i, i + 26)

    dist = np.expm1(7 * a[..., 2])
    dist = np.concatenate([dist, dist.transpose(0, 2, 1)], 1)
    clear = take(11) == 0
    power = take(29) * clear
    err = -12 * np.log(power.clip(1e-9, 1))
    miss = dist * np.deg2rad(err)
    screen = err <= 45
    near = err <= 5
    on = screen * np.exp(-miss / 14)
    old = (take(26) > 0) & (take(20) >= np.exp(-45 / 12))
    loaded, delay = readiness(z, kit, "kit")
    ready = (loaded & (delay <= 4))[:, :, None]
    wait = (loaded & (delay <= 12))[:, :, None]
    slow = take(13) < 0.24
    brake = (take(14) >= 0.4) & slow
    shot = take(17) > 0.26
    cue = b["cue"]
    foot = side(cue, 0, 6) > 0
    gun = side(cue, 3, 9) > 0
    if key == "mute":
        foot, gun = foot & False, gun & False
    return dict(
        screen=screen,
        near=near,
        on=on,
        old=old,
        ready=ready,
        wait=wait,
        slow=slow,
        brake=brake,
        shot=shot,
        foot=foot,
        gun=gun,
        err=err,
        miss=miss,
    )


def group(z, b, kit, key):
    s = signals(z, b, kit, key)
    screen, near, on, old, ready, wait, slow, brake, shot, foot, gun, err, miss = s.values()
    tight = screen & (miss <= 14)
    score = np.exp(-err / 3) * screen
    base = [screen, near, err <= 2, err <= 10, score, ready * near, wait * score, ready * screen, near * reverse(near)]
    scale = [tight, on, screen & (miss <= 7), screen & (miss <= 28), on * ready, on * wait, on * reverse(on)]
    mate = reverse(on * ready)
    help_ = (mate[:, :, None, :] * (1 - np.eye(5, dtype="f"))).max(3)
    if key == "pool":
        help_ = np.repeat(help_.reshape(-1, 2, 5, 5).max(2), 5, axis=1)
    danger = reverse(on * ready)
    if key == "motion":
        slow, brake = slow & False, brake & False
    extra = [
        near * old,
        on * old,
        on * slow,
        on * brake,
        near * slow,
        near * brake,
        on * shot,
        on * ready * slow,
        on * ready * ~old,
        screen * ~old * foot,
        screen * ~old * gun,
        near * gun,
        near * foot,
        screen * reverse(help_),
        on * reverse(help_),
        on * danger,
        ready * danger,
    ]
    terms = base + (scale if key != "angle" else []) + (extra if key not in ("angle", "focus") else [])
    x = np.stack([reverse(v) for v in terms], 3).astype("f")
    if key == "lag":
        x = x[z["anchor"]]
    if key == "peer":
        ok = (z["state"][np.arange(len(x))[:, None], local(z), 5] > 0).reshape(-1, 5)
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        donor = (np.arange(5) + ok[:, order].argmax(2) + 1) % 5
        x = x.reshape(len(ok), 5, 5, -1)[np.arange(len(ok))[:, None], donor].reshape(x.shape)
    assert np.isfinite(x).all()
    return x


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    y = truth(z)
    actual = collect(y[m])
    print("later", actual[:, :, 31:].sum(), "all falls", actual[:, :, 11:20:2].sum(), flush=True)
    y = tensor(y)
    live = tensor(mask)
    digest = sha256()
    x = inputs(z, b, kit)
    for key in MAIN + TEST:
        u = tensor(group(z, b, kit, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            v = torch.stack([fit(x, live, y, tr, te & m[None], seed, u) for seed in SEEDS]).mean(0).cpu().numpy()
            q = collect(v)
            check(q, mask[m])
            assert (q[:, :, 31:] <= q[:, :, 11:20:2] + 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            cost = (q - actual) ** 2
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                cost[:, :, :21].sum((1, 2)).mean(),
                cost[:, :, 31:].sum((1, 2)).mean(),
                flush=True,
            )
        del u
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
