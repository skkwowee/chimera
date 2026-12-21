"""Player-relative mechanics for each possible duel at a preplant cutoff.

The primary and weapon-switch clocks act as proxies for how many
ticks until the next shot. Recent recoil, movement, punch offsets and
reticle placement are separate. No subsequent shot, hit or death enters
the inputs. Cyclic controls change both participants within living teams.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data
from edgepick16 import read as board
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT
from volleyfirst16 import features


def load():
    with np.load(OUT / "reticleboard-local.npz") as f:
        return dict(f)


def clocks(x):
    base = x[:, :, 0] * 64
    primary = x[:, :, 3] * 0.5 - base
    switch = (x[:, :, 4] - x[:, :, 0]) * 64
    return np.fmax(primary, switch).clip(0, 128)


def alignment(now, aim=0):
    # Project a ray to two approximate heights, allowing for crouch.
    eye = now[:, :, 14:17].copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    a = eye[:, J] - eye[:, I]
    yaw = np.deg2rad(now[:, I, 12] + aim * now[:, I, 18])
    pitch = np.deg2rad(now[:, I, 13] + aim * now[:, I, 17])
    ray = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)

    def focus(v):
        length = np.linalg.norm(v, axis=2).clip(min=1)
        along = (v * ray).sum(2)
        degrees = np.rad2deg(np.arccos((along / length).clip(-1, 1)))
        distance = np.sqrt((length**2 - along**2).clip(min=0))
        return np.exp(-degrees / 3), np.exp(-distance / 14) * (along > 0)

    head, fine = focus(a)
    a[:, :, 2] -= 19 - 4 * now[:, J, 11]
    body, coarse = focus(a)
    return np.maximum(head, body), np.maximum(fine, coarse)


def build(raw, z, g):
    # If an old pose is absent use the most recent prior sampled pose.
    for k in range(1, raw.shape[1]):
        missing = ~np.isfinite(raw[:, k, :, -1])
        raw[:, k][missing] = raw[:, k - 1][missing]
    delay = clocks(raw[:, -1])
    raw = np.nan_to_num(raw)
    now = raw[:, -1]
    state = z["state"]
    ready = state[:, :, 16]
    near = state[:, :, 0]
    view = state[:, :, 9]
    aim = state[:, :, 2]
    active = ready * (0.15 + 0.85 * aim)
    live = z["valid"]

    def pair(*values):
        left, right = sides(np.stack(values, axis=2).astype("f") * live[:, :, None])
        return left - right

    wait = np.nan_to_num(delay[:, I])
    elapsed = np.minimum(wait / 32, 1.0)
    can = wait <= 1
    just = (wait > 0) & (wait <= 5)
    age = np.load(OUT / "fireclock-local.npz")["age"][g["r"]][:, I]
    fresh = (age >= 0) & (age <= 12)
    cooling = pair(
        ready * elapsed,
        active * elapsed,
        ready * just,
        ready * (wait > 8),
        ready * (wait > 32),
        active * can * view,
        ready * fresh,
        just * fresh,
        active * fresh,
        active * just,
        ready * elapsed * near,
    )
    accuracy = (now[:, I, 2] * 20).clip(0, 2)
    spray = (now[:, I, 1] / 6).clip(0, 2)
    recoil = (now[:, I, 5] / 6).clip(0, 2)
    slow = 1 - now[:, I, 7]
    scope = now[:, I, 10]
    crouch = now[:, I, 11]
    high = 1 / (1 + accuracy)
    recoil_features = pair(
        ready * accuracy,
        active * accuracy,
        spray,
        recoil,
        slow,
        scope,
        crouch,
        high * active,
        ready * high * can,
        scope * near,
        crouch * active,
        slow * aim,
        active * scope,
        active * view * high,
    )
    current, exact = alignment(now)
    adjusted, fine = alignment(now, 2)
    opposite, back = alignment(now, -2)

    def pose(a, b):
        return pair(
            a,
            b,
            a * ready,
            b * ready,
            a * view,
            b * view,
            a * fresh,
            b * fresh,
            a * high * ready,
            b * high * can * ready,
        )

    def dynamics(curr, prev, gap):
        past, precision = alignment(prev)
        focus, detail = alignment(curr)
        speed = np.linalg.norm(curr[:, I, 14:16] - prev[:, I, 14:16], axis=2) * (64 / gap)
        move = (speed / 200).clip(0, 1.5)
        turn = (curr[:, I, 12:14] - prev[:, I, 12:14] + 180) % 360 - 180
        turn = np.linalg.norm(turn, axis=2).clip(0, 30) / 30
        return pair(
            focus - past,
            detail - precision,
            focus * past,
            detail * precision,
            move,
            move * focus,
            turn,
            turn * focus,
            turn * move,
            (move < 0.25) * ready * focus,
        )

    return dict(
        clock=cooling,
        spray=recoil_features,
        plain=pose(current, exact),
        punch=pose(adjusted, fine),
        reverse=pose(opposite, back),
        fine=dynamics(now, raw[:, -4], 4),
        lag=dynamics(raw[:, -4], raw[:, -5], 4),
        coarse=dynamics(now, raw[:, -6], 16),
    )


def main():
    z, _ = board()
    g, _ = data()
    r = g["r"]
    np.testing.assert_array_equal(r, z["r"])
    with np.load(OUT / "reticleraw-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        raw = f["x"]
    delay = clocks(raw[:, -1])
    live = g["live"]
    assert np.isfinite(delay[live]).all()
    np.testing.assert_array_equal(live, raw[:, -1, :, -1] > 0)
    mats = build(raw, z, g)
    mats["base"] = features(z, g)["full"]
    for key in ("path", "team"):
        with np.load(OUT / f"reticle{key}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            mats[key] = f["x"]
    peer = g["peer"][:, I[:25]] * 5 + g["peer"][:, J[:25]] % 5
    valid = sides(z["valid"])[0]
    assert valid[np.arange(len(r))[:, None], peer][valid].all()
    rows = []
    for key, x in mats.items():
        assert np.isfinite(x).all()
        rows.append(
            dict(
                block=key,
                width=x.shape[2],
                pairs=valid.sum(),
                nonzero=x[valid].any(1).sum(),
                mean=np.abs(x[valid]).mean(),
            )
        )
    np.savez(OUT / "reticleboard-local.npz", r=r, peer=peer, delay=delay, valid=valid, **mats)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "reticleboard.csv", index=False)


if __name__ == "__main__":
    main()
