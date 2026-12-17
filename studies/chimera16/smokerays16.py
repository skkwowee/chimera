"""Development-only geometric smoke proxy for the last two replay frames.

Use a fixed ellipsoid around each active detonation, with horizontal radius
144 and vertical radius 100 centered 60 units above the detonation. These
are heuristic dimensions. The proxy ignores bloom and fade, wall clipping,
airflow, temporary holes, and actual rendered density. A positive value
does not imply impaired visibility or establish what any player saw.
"""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development

# isort: split
from eventclock15 import rounds
from objectives15 import DemoParser, sources


def extract(path):
    demo = DemoParser(str(path))
    pairs = rounds(demo)
    events = []
    for kind in ("detonate", "expired"):
        frame = demo.parse_event("smokegrenade_" + kind)
        values = frame[["tick", "entityid", "x", "y", "z"]].to_numpy(float) if len(frame) else np.empty((0, 5))
        assert np.isfinite(values).all()
        events.append(values)
    return dict(rounds=np.asarray(pairs), start=events[0], end=events[1])


def crosses(h, centers):
    eye = h[:, :3].astype(float)
    torso = eye.copy()
    duck = h[:, 11]
    eye[:, 2] += 64 - 18 * duck
    torso[:, 2] += 45 - 14 * duck
    scale = np.array([144, 144, 100])
    ray = (torso[None] - eye[:, None]) / scale
    offset = (np.asarray(centers)[:, None, None, :] + [0, 0, 60] - eye[None, :, None, :]) / scale
    t = ((offset * ray).sum(-1) / (ray**2).sum(-1).clip(min=1e-12)).clip(0, 1)
    inside = ((offset - t[..., None] * ray) ** 2).sum(-1) <= 1
    live = h[:, 5] > 0
    return inside.any(0) & live[:, None] & live[None, :] & ~np.eye(10, dtype=bool)


def render(rows, h, table):
    frames = h.shape[1]
    out = np.zeros((len(rows), frames, 10, 10), np.float32)
    for k, ix in rows.groupby("round").indices.items():
        start, stop = table["rounds"][k - 1]
        events = []
        for kind in ("start", "end"):
            for tick, key, x, y, z in table[kind]:
                if start <= tick <= stop:
                    events.append((tick, kind, key, (x, y, z)))
        if not events:
            continue
        events.sort(reverse=True)
        now = start + rows.iloc[ix].seconds.to_numpy() * 64
        ticks = now[:, None] - 32 * np.arange(frames - 1, -1, -1)
        assert ticks.min() >= start and ticks.max() <= stop
        active = {}
        for pos in ticks.ravel().argsort():
            j, f = divmod(pos, frames)
            tick = ticks[j, f]
            while events and events[-1][0] <= tick:
                when, kind, key, xyz = events.pop()
                if kind == "start":
                    active[key] = (when, xyz)
                else:
                    active.pop(key, None)
            # Cap stale events on replays with missing expiry records.
            centers = [xyz for when, xyz in active.values() if tick - when < 23 * 64]
            if centers:
                out[ix[j], f] = crosses(h[ix[j], f], centers)
    return out


def check():
    # The two observed frames are ticks 608 and 640. Future expiry must
    # not suppress an active center at either of those ticks.
    rows = pd.DataFrame({"round": [1], "seconds": [10]})
    poses = np.zeros((1, 2, 10, 14))
    poses[:, :, :2, 5] = 100
    poses[:, :, 1, 0] = 600
    for start, end, expected in ((608, 640, [1, 0]), (609, 641, [0, 1]), (641, 700, [0, 0]), (608, 641, [1, 1])):
        data = dict(rounds=[[0, 1000]], start=[[start, 12, 300, 0, 0]], end=[[end, 12, 300, 0, 0]])
        rays = render(rows, poses, data)
        np.testing.assert_array_equal(rays[0, :, 0, 1], expected)
        assert rays.sum() == 2 * sum(expected)
    # A center behind the viewer cannot block this finite segment.
    assert not crosses(poses[0, 0], [[-200, 0, 0]]).any()
    # Eye and torso heights make this near-tangent case directional.
    edges = crosses(poses[0, 0], [[0, 0, 100]])
    assert edges[0, 1] and not edges[1, 0]


def main():
    check()
    d, h, _, _ = development()
    names = d.series.astype(str) + "/" + d.demo
    out = np.zeros((len(d), 2, 10, 10), np.float32)
    cache = OUT / "smokecenters_local"
    cache.mkdir(exist_ok=True)
    done = set()
    for path, name in sources():
        ix = np.flatnonzero(names == name)
        if not len(ix):
            continue
        assert name not in done
        file = cache / (name.replace("/", "_") + ".npz")
        if not file.exists():
            np.savez(file, **extract(path))
        with np.load(file) as saved:
            table = dict(saved)
        out[ix] = render(d.iloc[ix], h[ix, -2:], table)
        done.add(name)
        print(len(done), names.nunique(), len(table["start"]), int(out[ix].sum()), flush=True)
        if "--test" in sys.argv:
            return
    assert done == set(names)
    live = h[:, -2:, :, 5] > 0
    assert not out[~live].any() and not out.swapaxes(-1, -2)[~live].any()
    assert not np.diagonal(out, axis1=-1, axis2=-2).any()
    print(out.shape, out.sum((0, 2, 3)), flush=True)
    np.save(OUT / "smokerays-local.npy", out)


if __name__ == "__main__":
    main()
