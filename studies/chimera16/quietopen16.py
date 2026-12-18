"""Hidden steps vs fast silent movement on the same development time grid.

Exactly one recorded footstep 0..7 ticks before the anchor vs no step
in the same 32-tick bin or next bin. Skip the straddling 125 ms interval.
Four static rays must be blocked at the anchor. Reception is unknown.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from fastquiet16 import compare
from sight16 import TriangleMesh, clear, rtcore_scene

OUT = Path("outputs/chimera16")


def observations():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    sound = np.load(OUT / "demosound-local.npz")
    events = sound["events"]
    pos = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    active = events[:, 5, :, 1]
    step = (active[..., 0] == 1) & (active[..., 1] < 8)
    quiet = ~events[:, 5:7, :, 1, 0].any(1)
    live = (pos[:, 3:13, :, 5] > 0).all(1)
    speed = np.linalg.norm(np.diff(pos[:, 3:13, :, :2], axis=1), axis=3) * 8
    ok = live & (speed.max(1) < 500) & sound["available"][:, None]
    source = ok & (step | quiet) & (speed[:, 4] >= 100)
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(rival & source[:, None] & ok[:, :, None] & ~sight[:, -3].any(-1))
    gap = pos[r, 8, j, :3] - pos[r, 8, i, :3]
    dist = np.linalg.norm(gap, axis=1)
    lag = active[r, j, 1]
    listener = pos[r, 8, i, :3] + (pos[r, 7, i, :3] - pos[r, 8, i, :3]) * (lag[:, None] / 8)
    reach = np.linalg.norm(active[r, j, 3:] - listener, axis=1) <= active[r, j, 2]
    valid = (dist <= 1100) & (quiet[r, j] | reach)
    theta = np.rad2deg(np.arctan2(gap[:, 1], gap[:, 0]))
    err = abs((pos[r, 3:13, i, 3] - theta[:, None] + 180) % 360 - 180)
    s, v = speed[r, :, j], speed[r, :, i]
    stable = ~fire[r, :, i].any(1) & ~fire[r, :, j].any(1)
    stable &= (pos[r, 3, i, 5] == pos[r, 12, i, 5]) & (pos[r, 3, j, 5] == pos[r, 12, j, 5])
    frame = pd.DataFrame(
        dict(
            series=d.series.to_numpy()[r],
            scored=r < len(scored),
            side=i // 5,
            event=10 * r + i,
            step=step[r, j],
            wait=lag * 1000 / 64,
            distance=dist,
            angle=err[:, 4],
            stable=stable,
            old=s[:, :2].mean(1),
            recent=s[:, 2:4].mean(1),
            current=s[:, 4],
            early=v[:, :2].mean(1),
            last=v[:, 2:4].mean(1),
            before=err[:, 0] - err[:, 4],
            fresh=~events[r, 4, j, 1, 0].astype(bool),
        )
    )
    for k in [2, 4]:
        frame[f"turn{k}"] = err[:, 5] - err[:, 5 + k]
        frame[f"prior{k}"] = err[:, 4 - k] - err[:, 4]
        frame[f"brake{k}"] = v[:, 4 - k : 4].mean(1) - v[:, 5 : 5 + k].mean(1)
    frame["row"], frame["i"], frame["j"] = r, i, j
    frame["theta"] = theta
    frame = frame[valid].reset_index(drop=True)
    return annotate(d, frame, pos, sight)


def annotate(d, f, pos, sight):
    """Four static rays at 8 Hz. Interpolate crouch between archived poses.
    Geometry is not proof of actual vision. Later openings are descriptive.
    """
    base = OUT.parent / "chimera12"
    duck = np.concatenate(
        [np.load(base / folder / "history.npy", mmap_mode="r")[:, -3:, :, 11] for folder in ("", "extra")]
    )
    r, i, j = f[["row", "i", "j"]].to_numpy().T
    open_ray = np.zeros((len(f), 9), bool)
    live = (pos[r, 8:, i, 5] > 0) & (pos[r, 8:, j, 5] > 0)
    for name, ids in f.groupby(d["map"].to_numpy()[r]).indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ix, t = np.where(live[ids])
        a = ids[ix]
        x = r[a]

        def point(player, height, scale, a=a, x=x, t=t):
            k = player[a]
            p = pos[x, t + 8, k, :3].copy()
            amount = duck[x, t // 4, k] * (1 - t % 4 / 4) + duck[x, (t + 3) // 4, k] * (t % 4 / 4)
            p[:, 2] += height - scale * amount
            return p

        eye, body, head = point(i, 64, 18), point(j, 45, 14), point(j, 64, 18)
        delta = body - eye
        offset = np.column_stack([-delta[:, 1], delta[:, 0], np.zeros(len(a), dtype="f")])
        offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(min=1)
        open_ray[a, t] = np.logical_or.reduce(
            [clear(scene, eye, p) for p in (head, body, body + offset, body - offset)]
        )
        del mesh, scene, tri
    np.testing.assert_array_equal(open_ray[:, ::4], sight[r, -3:, i, j].any(-1))
    f["opening"] = np.where(open_ray.any(1), open_ray.argmax(1), 99)
    f["survive"] = live.all(1)
    f["visible500"] = np.load(OUT / "pastview-local.npz")["possible"][r, -2, i, j]
    err = abs((pos[r, 8:, i, 3] - f.theta.to_numpy()[:, None] + 180) % 360 - 180)
    for k in range(9):
        f[f"e{k}"] = err[:, k]
    return f


def main():
    f = observations()
    rows = []
    for name, g in dict(
        all=f,
        strict=f,
        opening=f[f.opening <= 4],
        blocked=f[f.opening > 4],
        blocked_stable=f[(f.opening > 4) & f.stable],
        blocked_strict=f[f.opening > 4],
        late=f[f.opening.between(5, 8) & f.survive],
        never=f[(f.opening == 99) & f.survive],
    ).items():
        a, b = compare(g, "strict" in name)
        if not len(a):
            continue
        row = dict(scope=name, pairs=len(a))
        for label, z in [("step", a), ("quiet", b)]:
            row[label + "_open"] = (z.opening <= 4).mean()
            row[label + "_visible500"] = z.visible500.mean()
            row[label + "_prior"] = z.before.mean()
            row[label + "_250"] = z.turn2.mean()
            row[label + "_500"] = z.turn4.mean()
            row[label + "_gain"] = (z.turn4 - z.before).mean()
            row[label + "_later"] = (z.e4 - z.e8)[z.survive].mean()
            t = z.opening.to_numpy()
            e = z[[f"e{k}" for k in range(9)]].to_numpy()
            # Require 250 ms fully before and after, omitting the
            # interval in which the first static ray opens.
            k = np.where((t >= 3) & (t <= 6) & z.survive.to_numpy())[0]
            row[label + "_aligned"] = len(k)
            if len(k):
                row[label + "_preopen"] = (e[k, t[k] - 3] - e[k, t[k] - 1]).mean()
                row[label + "_postopen"] = (e[k, t[k]] - e[k, t[k] + 2]).mean()
        row["diff"] = row["step_gain"] - row["quiet_gain"]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "quietopen.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
