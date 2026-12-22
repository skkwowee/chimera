"""Ulmus. Cover and fire for each opposing pair, Salal development sample.

At fresh damage or tick +16, include only living pairs. Extend all
actors simultaneously along the preceding 16 ticks of motion. The
projected nine-point angular openings use Tupelo's static wall, floor
and smoke tests in either direction. Preserve actual directed damage
through the cutoff and separately store future gun hits, kills and
the time of death. Future timestamps are labels only. Slots follow
Salal's wounded side first. Raw data stay local.
"""

from pathlib import Path

import numpy as np
from history16 import OUT, development
from irokobank16 import K, V
from salalbank16 import FILE
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from tupelobank16 import BANK as OLD
from tupelonet16 import block

BANK = OUT / "ulmusbank-local.npz"
REV = 5 * K + V % 5


def events(t, dt=16):
    assert dt in (0, 16)
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(t["r"])
    duel = np.full((n, 50), 999, dtype=np.int16)
    past = np.zeros((n, 50, 4), "f")
    killer = np.full((n, 10), 6, dtype=np.int64)
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    live = t["alive"][:, :, dt // 8]
    lost = live & (t["dt"] <= 128)
    killer[lost] = 5
    for b, (a, k) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, hp = ev[a:k].T
        lag = tick - t["clock"][b]
        valid = (lag > dt - 32) & (lag <= 128) & (gun > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hit = valid & (kind == 0) & (hp > 0)
        I = t["order"][b, i]
        J = t["order"][b, j]
        edge = I * 5 + J % 5
        seen = hit & (lag <= dt)
        np.add.at(past[b], (edge[seen], (lag[seen] + 31 - dt) // 8), hp[seen] / 100)
        later = hit & (lag > dt)
        np.minimum.at(duel[b], edge[later], lag[later])
        death = valid & (lag > dt) & (kind == 1)
        killer[b, J[death]] = I[death] % 5
    assert np.array_equal(killer < 6, lost)
    ok = live[:, V] & live[:, K]
    assert not (duel[~ok] < 999).any()
    death = killer[:, V] == K % 5
    assert not death[~ok].any()
    print("gun kills lacking positive damage", int((duel[:, REV][death] > 128).sum()), "of", death.sum())
    print(n, "losses by label", np.bincount(killer.ravel()), "hits", (duel < 999).sum())
    return dict(killer=killer, duel=duel, past=past)


def probes(d, t, g=5):
    assert g in (3, 5)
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

    eligible = live[:, V] & live[:, K]
    out = np.zeros((n, 50, 4, 6), "f")
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, pair = np.where(eligible[ix, :25])
        a = V[pair]
        r = ix[q]
        b = K[pair]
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
            out[row, np.r_[pair, REV[pair]], h] = block(vals, False)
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

    print("edge frames", eligible.sum(), out.mean())
    assert np.isfinite(out).all() and not out[~eligible].any()
    with np.load(OLD) as f:
        np.testing.assert_array_equal(t["e"], f["e"])
        reference = block(f[f"ray{g}"], False)
    row = np.arange(n)[:, None]
    k = np.arange(5) * 5 + t["threat"][:, None] % 5
    for j, idx in enumerate((k, REV[k])):
        np.testing.assert_allclose(out[row, idx], reference[:, :, :, j], atol=0.0001)
    return out


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    fields = dict(e=t["e"], **events(t), ray=probes(d, t))
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in fields.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **fields)


if __name__ == "__main__":
    main()
