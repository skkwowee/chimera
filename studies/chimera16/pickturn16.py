"""Event-centered turn and approach to a pickup location, with a teammate placebo."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from sight16 import TriangleMesh, clear, rtcore_scene
from social16 import peer_index


def links(d):
    data = np.load(OUT / "pickpose-local.npz")
    r, g, j = data["index"].T
    pose = data["pose"]
    events = np.load(OUT / "pickclock-local.npy")[r, g, j]
    lag = 32 * (7 - g) + events[:, 1]
    assert (lag > 32).all() and (events[:, 0] == 1).all()
    gap = np.linalg.norm(events[:, 3:] - pose[np.arange(len(r)), 2, j, 1:4], axis=1)
    print("Event to tick distance", np.quantile(gap, [0.5, 0.95, 1]))
    assert gap.max() < 16
    live = (pose[:, :, :, 0] > 0).all(1)
    source_live = pose[np.arange(len(r)), 2, j, 0] > 0
    ok = live & (np.arange(10) // 5 != j[:, None] // 5) & source_live[:, None]
    a, i = np.where(ok)
    listener = pose[a, :, i]
    source = pose[a, 2, j[a]]
    source[:, 1:4] = events[a, 3:]
    distance = np.linalg.norm(source[:, 1:4] - listener[:, 2, 1:4], axis=1)
    blocked = np.zeros(len(a), bool)
    for name, idx in d.groupby("map").indices.items():
        m = np.isin(r[a], idx)
        if not m.any():
            continue
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        eye = listener[m, 2, 1:4].copy()
        eye[:, 2] += 64 - 18 * listener[m, 2, 6]
        body = source[m, 1:4].copy()
        body[:, 2] += 45 - 14 * source[m, 6]
        head = source[m, 1:4].copy()
        head[:, 2] += 64 - 18 * source[m, 6]
        v = body - eye
        off = np.c_[-v[:, 1], v[:, 0], np.zeros(len(v))]
        off *= 12 / np.linalg.norm(off, axis=1, keepdims=True).clip(min=1)
        blocked[m] = ~np.logical_or.reduce([clear(scene, eye, p) for p in (body, head, body + off, body - off)])
        del mesh, scene, tri

    def behavior(origin):
        delta = origin - listener[:, 2, 1:4]
        theta = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
        err = np.abs((theta[:, None] - listener[:, :, 4] + 180) % 360 - 180)
        axis = delta / np.linalg.norm(delta, axis=1, keepdims=True).clip(min=1)
        motion = (listener[:, :, 1:4] * axis[:, None]).sum(2)
        return (
            err[:, 2],
            err[:, 0] - err[:, 2],
            err[:, 2] - err[:, 4],
            motion[:, 2] - motion[:, 0],
            motion[:, 4] - motion[:, 2],
        )

    angle, before, after, move0, move1 = behavior(source[:, 1:4])
    other = peer_index(pose[:, 2, :, 0] > 0)[a, j[a]]
    _, old, now, _, _ = behavior(pose[a, 2, other, 1:4])
    frame = pd.DataFrame(
        dict(
            row=r[a],
            event=a,
            lag=lag[a],
            source=j[a],
            listener=i,
            silent=events[a, 2].astype(bool),
            distance=distance,
            blocked=blocked,
            angle=angle,
            before=before,
            after=after,
            motion_before=move0,
            motion_after=move1,
            peer_before=old,
            peer_after=now,
            alternate=other != j[a],
        )
    )
    return frame


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z = links(d)
    z.to_pickle(OUT / "pickturn-local.pkl")
    f = z[z.row < n].sort_values("distance").drop_duplicates("event").copy()
    f["tick"] = d.seconds.to_numpy()[f.row] * 64 - f.lag
    for col in ["series", "demo", "round"]:
        f[col] = d[col].to_numpy()[f.row]
    f = f.drop_duplicates(["series", "demo", "round", "tick", "source"])
    rows = []
    for label, x in [
        ("all", f),
        ("near", f[f.distance <= 1200]),
        ("blocked", f[(f.distance <= 1200) & f.blocked]),
        ("far", f[f.distance > 1200]),
    ]:
        for silent, y in x.groupby("silent"):
            p = y[y.alternate]
            rows.append(
                dict(
                    group=label,
                    silent=silent,
                    events=len(y),
                    series=y.series.nunique(),
                    distance=y.distance.mean(),
                    angle=y.angle.mean(),
                    before=y.before.mean(),
                    after=y.after.mean(),
                    gain=(y.after - y.before).mean(),
                    approach=(y.motion_after - y.motion_before).mean(),
                    paired=len(p),
                    toward=(p.after - p.before).mean(),
                    peer=(p.peer_after - p.peer_before).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "pickturn.csv", index=False)


if __name__ == "__main__":
    main()
