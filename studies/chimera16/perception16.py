"""Offline estimates of potential visibility for all ordered live replay pairs."""

import sys

import numpy as np
from detour16 import features
from firstrike16 import I, J, main
from history16 import DEST, OUT
from social16 import peer_index


def frame(x, scope):
    live = x[..., 5] > 0
    valid = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    eye = x[..., :3].copy()
    eye[..., 2] += 64 - 18 * x[..., 11]
    body = x[..., :3].copy()
    body[..., 2] += 45 - 14 * x[..., 11]
    diff = body[:, None] - eye[:, :, None]
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    c, s = np.cos(yaw), np.sin(yaw)
    f = np.stack([c * np.cos(pitch), s * np.cos(pitch), -np.sin(pitch)], -1)
    side = np.stack([-s, c, np.zeros_like(c)], -1)
    up = np.cross(f, side)
    forward = (f[:, :, None] * diff).sum(-1)
    across = abs((side[:, :, None] * diff).sum(-1))
    high = abs((up[:, :, None] * diff).sum(-1))
    # Nominal 16:9 reference viewport and a narrower sensitivity mask when scoped.
    wide = valid & (across < forward * 4 / 3) & (high < forward * 0.75)
    narrow = wide & (across < forward * 0.45) & (high < forward * 0.3)
    return wide, wide & (~scope[:, :, None] | narrow)


def channels(h, utility):
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -2:]
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")
    wide, view = [
        np.stack(z, axis=1) for z in zip(*(frame(h[:, k], obs[:, k, :, 2] > 0) for k in (-2, -1)), strict=True)
    ]
    wall = rays.any(-1)
    plausible = wall & view
    info = dict(wide=wide, view=view, wall=wall, available=plausible)
    if utility:
        smoke = np.load(OUT / "smokerays-local.npy") > 0
        flash = np.load(OUT / "flashleft-local.npy")
        assert flash.shape == h[:, -2:, :, 5].shape and np.isfinite(flash).all()
        info.update(
            smoke=smoke, flash=flash, clear=plausible & ~smoke, unimpaired=plausible & ~smoke & (flash[..., None] <= 0)
        )
    return info


def builder(h):
    valid, models = features(h)
    base = models["directed"]
    del models
    utility = "--utility" in sys.argv
    info = channels(h, utility)
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")
    idx = peer_index(h[:, -1, :, 5] > 0)
    row = np.arange(len(h))[:, None]

    def both(v, rotate=False):
        if rotate:
            return [v[row, I, idx[:, J]], v[row, J, idx[:, I]]]
        return [v[:, I, J], v[:, J, I]]

    viewport = np.dstack([base, *both(info["wide"][:, 1]), *both(info["view"][:, 1])])

    def static(rotate):
        cols = []
        for m in (
            info["wall"][:, 1],
            rays[:, 1].mean(-1, dtype=np.float32),
            info["available"][:, 1],
            info["available"][:, 0],
        ):
            cols.extend(both(m, rotate))
        return np.dstack([viewport, *cols, cols[4] * base[..., 10], cols[5] * base[..., 11]])

    actual = static(False)
    if not utility:
        return valid, dict(view=viewport, wall=actual, rotated=static(True))

    def add(use_smoke, use_flash, rotate=False):
        z = [actual]
        if use_smoke:
            for k in (0, 1):
                z.extend(both(info["smoke"][:, k], rotate))
                screen = info["smoke"][:, k]
                if rotate:
                    screen = np.take_along_axis(screen, idx[:, None, :], axis=2)
                z.extend(both(info["available"][:, k] & ~screen))
        if use_flash:
            flash = info["flash"]
            if rotate:
                flash = np.take_along_axis(flash, idx[:, None, :], axis=2)
            for i in (I, J):
                z.extend([flash[:, 1, i].clip(max=2) / 2, flash[:, 1, i] > 0, flash[:, 0, i] > 0])
            possible = info["available"][:, 1]
            if use_smoke:
                screen = info["smoke"][:, 1]
                if rotate:
                    screen = np.take_along_axis(screen, idx[:, None, :], axis=2)
                possible = possible & ~screen
            z.extend(both(possible & (flash[:, 1, :, None] <= 0)))
        return np.dstack(z)

    return valid, dict(smoke=add(True, False), flash=add(False, True), both=add(True, True), peer=add(True, True, True))


if __name__ == "__main__":
    main(builder, "obscure" if "--utility" in sys.argv else "sight")
