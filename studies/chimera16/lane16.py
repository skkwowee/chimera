"""Build spectator smoke intersections for latest matched firearm shots at development cutoffs."""

import numpy as np
from forkangle16 import Angles
from formshot16 import intersects
from history16 import OUT, development
from risknav16 import centers


def main():
    d = development()[0]
    age = np.load(OUT / "fireclock-local.npz")["age"]
    raw = np.load(OUT / "bulletpose-local.npy", mmap_mode="r")
    r, j = np.where((age >= 0) & (age < 96) & (raw[..., 0] == age + 1))
    lag = age[r, j]
    shot = d.iloc[r].copy()
    shot["seconds"] = shot.seconds - lag / 64
    clouds = centers(shot, None)
    a = raw[r, j]
    start = a[:, 1:4].copy()
    pitch, yaw = np.deg2rad(a[:, 4]), np.deg2rad(a[:, 5])
    aim = np.c_[np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
    length = np.zeros(len(r))
    for name, ix in shot.groupby("map").indices.items():
        mesh = Angles(name, None)
        length[ix] = mesh.scene.run(start[ix], aim[ix], query="DISTANCE").clip(0, 2000)
    inside = intersects(start, aim[:, None] * 0, clouds)[:, 0]
    hit = intersects(start, aim[:, None] * length[:, None, None], clouds)[:, 0]
    assert hit[inside].all() and np.isfinite(length).all()
    smoke = hit & ~inside
    np.savez(OUT / "lane-local.npz", r=r, j=j, lag=lag, smoke=smoke, inside=inside, start=start, aim=aim, length=length)
    print(len(r), inside.sum(), smoke.sum())


if __name__ == "__main__":
    main()
