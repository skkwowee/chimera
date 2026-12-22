"""Tupelo. Body-width opportunities and actual actor responses after a hit.

Keep all development Salal episodes, timestamps, side order, trades
and first teammate hits. Build geometry using only the clock in question.
For each living member of the wounded side versus the shooter, test
rays in both directions to nine samples at the present and 16, 32 and
48 ticks of continued planar motion. Eye and torso wall checks and
floor probes stop the projection. Freeze aim, stance and active smoke.
Store a per-point line flag and aim closeness. No ballistics, perception
or future poses. Firing, injury and kill clocks are labels only.
"""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from salalbank16 import FILE
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

BANK = OUT / "tupelobank-local.npz"


def events(t):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(t["r"])
    out = np.full((n, 2, 10, 4), 999, dtype=np.int16)
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    for b, (a, k) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, hp = ev[a:k].T
        lag = tick - t["clock"][b]
        mask = (lag > 0) & (lag <= 128) & (gun > 0) & (i >= 0)
        enemy = (j >= 0) & (i // 5 != j // 5)
        hit = mask & enemy & (kind == 0) & (hp > 0)
        shoot = mask & (kind == 2)
        kill = mask & enemy & (kind == 1)
        for col, (ok, who) in enumerate(((shoot, i), (hit, j), (hit, i), (kill, i))):
            loc = t["order"][b, who[ok]]
            delay = lag[ok]
            np.minimum.at(out[b, 0, :, col], loc, delay)
            later = delay > 16
            np.minimum.at(out[b, 1, :, col], loc[later], delay[later])
        helped = hit & (j == t["i"][b]) & (i != t["j"][b])
        assert lag[helped].min(initial=999) == t["first"][b]
    for m in range(2):
        assert (out[:, m] > m * 16).all()
        print(m, (out[:, m] < 999).sum((0, 1)))
    return out


def probes(d, t, g):
    n = len(t["r"])
    frame = d.iloc[t["r"]].reset_index(drop=True)
    frame["seconds"] = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64 + (g - 3) / 8
    smoke = clouds(frame)
    x = t["pos"][:, :, g]
    # Impact has an offset of -16 two grid entries earlier as does +16.
    velocity = x[..., :3] - t["pos"][:, :, g - 2, :3]
    velocity[..., 2] = 0
    velocity *= np.minimum(1, 62.5 / np.linalg.norm(velocity, axis=-1, keepdims=True).clip(min=1))
    yaw, pitch = np.deg2rad(x[..., 3]), np.deg2rad(x[..., 4])
    face = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    center = np.repeat(x[:, :, None, :3], 3, axis=2)
    center[..., 2] += np.array([64, 45, 23]) - x[..., 11, None] * np.array([18, 14, 7])
    live = t["alive"][:, :, g - 3]
    shooter = t["threat"]
    eligible = live[:, :5] & live[np.arange(n), shooter, None]
    out = np.zeros((n, 5, 4, 2, 9, 2), "f")
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, a = np.where(eligible[ix])
        r = ix[q]
        b = shooter[r]
        row = np.r_[r, r]
        slot = np.r_[a, b]
        u = np.arange(len(row))
        rev = (u + len(a)) % len(u)
        v = velocity[row, slot]
        start = x[row, slot, :3]
        points = center[row, slot].copy()
        look = face[row, slot]

        def unit(z):
            return z / np.linalg.norm(z, axis=-1, keepdims=True).clip(min=1.0e-5)

        for h in range(4):
            eye = points[:, 0]
            dist = eye[rev] - eye
            normal = unit(np.c_[-dist[:, 1], dist[:, 0], np.zeros(len(dist), "f")])
            lateral = normal[:, None, None, :] * np.array([0, 9, -9], "f")[None, None, :, None]
            target = (points[rev, :, None] + lateral).reshape(len(eye), 9, 3)
            src = np.repeat(eye, 9, axis=0)
            dst = target.reshape(-1, 3)
            ok = clear(scene, src, dst)
            j = np.flatnonzero(ok)
            if len(j):
                ok[j] &= ~obscured(smoke, row[j // 9], src[j], dst[j])
            direction = unit(target - eye[:, None])
            aim = (direction * look[:, None]).sum(2).clip(-1, 1)
            close = np.exp(-np.degrees(np.arccos(aim)) / 8)
            vals = np.stack([ok.reshape(-1, 9), close], -1)
            out[r, a, h] = np.stack(np.split(vals, 2), 1)
            if h == 3:
                break
            k = np.flatnonzero((v * v).sum(1) > 0)
            if not len(k):
                continue
            step = v[k]
            foot = start[k] + step
            safe = clear(scene, eye[k], eye[k] + step) & clear(scene, points[k, 1], points[k, 1] + step)
            safe &= ~clear(scene, foot + np.array([0, 0, 18], "f"), foot - np.array([0, 0, 42], "f"))
            v[k[~safe]] = 0
            start = start + v
            points += v[:, None, :]
        del mesh, scene, tri
    print(g, eligible.sum(), out.mean(), (out[..., 0].any(-1) & ~out[..., ::3, 0].any(-1)).sum())
    assert np.isfinite(out).all() and not out[~eligible].any()
    return out


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    fields = dict(e=t["e"], event=events(t))
    for g in (5, 3):
        fields[f"ray{g}"] = probes(d, t, g)
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **fields)


if __name__ == "__main__":
    main()
