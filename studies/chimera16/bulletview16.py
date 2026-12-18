"""Sensitivity to measured intermediate visibility and damage selection.
Latest-shot lag 32..95 ticks. Observer alive through the response.
Use half-second visibility plus pre-shot static ray from bullet origin.
Post-event conditioning changes support and can remove genuine responses.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT = Path("outputs/chimera16")


def data():
    base = OUT.parent / "chimera12"
    scored = pd.read_csv(base / "rows.csv")
    d = pd.concat([scored, pd.read_csv(base / "extra/rows.csv")], ignore_index=True)
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    g = np.load(OUT / "bulletpose-local.npy")
    fire = np.load(OUT / "fireclock-local.npz")
    lag = g[..., 0].astype(int) - 1
    valid = (lag >= 32) & (lag < 96) & (lag == fire["age"])
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    r, i, j = np.where(valid[:, :, None] & opp)
    a = g[r, i]
    age = lag[r, i]
    t = 3 - age // 32
    p = 15 - age // 8
    b = p + 1
    frac = (1 - age % 8 / 8)[:, None]
    target = z[r, p, j, :3] * (1 - frac) + z[r, b, j, :3] * frac
    delta = target - a[:, 1:4]
    delta[:, 2] += 45
    dist = np.linalg.norm(delta, axis=1)
    pitch, yaw = np.deg2rad(a[:, 4]), np.deg2rad(a[:, 5])
    direction = np.c_[np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)]
    err = np.degrees(np.arccos(((delta * direction).sum(1) / dist.clip(min=1)).clip(-1, 1)))
    unit = delta[:, :2] / np.linalg.norm(delta[:, :2], axis=1, keepdims=True).clip(min=1)

    def movement(k):
        v = (z[r, k, j, :2] - z[r, k - 2, j, :2]) * 4
        speed = np.linalg.norm(v, axis=1)
        radial = (unit * v).sum(1)
        lateral = abs(v[:, 0] * unit[:, 1] - v[:, 1] * unit[:, 0])
        return speed, radial, lateral

    speed, radial, lateral = movement(p)
    speed2, radial2, lateral2 = movement(b + 2)
    preaim = abs((np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) - z[r, p, j, 3]) % 360 - 180)
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -5:]
    sight = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, -5:]
    counts = fire["counts"]
    contact = np.load(OUT.parent / "chimera15/contact_local.npy", mmap_mode="r")[:, -4:]
    f = pd.DataFrame(
        dict(
            scored=r < len(scored),
            event=10 * r + i,
            listener=j,
            series=d.series.to_numpy()[r],
            roundid=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
            ct=j >= 5,
            dist=dist,
            angle=err,
            aim=preaim,
            seen=view[r, t, j, i],
            blocked=~sight[r, t, j, i].any(1),
            age=age,
            speed=speed,
            radial=radial,
            lateral=lateral,
            post_speed=speed2,
            post_lateral=lateral2,
            prestop=speed < 40,
            moving=speed >= 80,
            stop=speed2 < 40,
            pre_side=(speed >= 40) & (lateral > abs(radial)),
            side=(speed2 >= 40) & (lateral2 > abs(radial2)),
            pre_fire=counts[r, t - 1, j] > 0,
            post_fire=counts[r, t + 1, j] > 0,
            pre_hit=contact[r, t - 1, j, i] > 0,
            post_hit=contact[r, t + 1, j, i] > 0,
            clean=(z[r, 4 * (t - 1), j, 5] == z[r, 4 * (t + 2), j, 5]) & (z[r, 4 * (t + 2), j, 5] > 0),
            source_alive=z[r, 4 * (t + 1), i, 5] > 0,
        )
    )
    f["prior_speed"] = movement(p - 2)[0]
    f["prior_side"] = movement(p - 2)[2]
    f["pre_clean"] = z[r, 4 * (t - 1), j, 5] == z[r, p, j, 5]
    f["hurt"] = z[r, p, j, 5] != z[r, b + 2, j, 5]
    f["during"] = counts[r, t, j] > 0
    f["after_view"] = view[r, t + 1, j, i]
    f["after_ray"] = sight[r, t + 1, j, i].any(1)
    f["late_view"] = view[r, t + 2, j, i]
    f["late_ray"] = sight[r, t + 2, j, i].any(1)
    f["survive"] = z[r, -1, i, 5] > 0
    f["reverse_view"] = view[r, t + 1, i, j]
    cache = np.load(OUT / "bulletray-local.npz")
    rays = np.full((len(g), 50), -1)
    rays[cache["r"], cache["e"]] = cache["meta"][:, 1]
    f["shot_ray"] = rays[r, i * 5 + j % 5]
    f["both"] = f.survive & (z[r, -1, j, 5] > 0)
    assert (f.loc[f.both, "shot_ray"] >= 0).all()

    from sight16 import TriangleMesh, clear, rtcore_scene

    duck = np.concatenate(
        [np.load(base / folder / "history.npy", mmap_mode="r")[:, -5:, :, 11] for folder in ("", "extra")]
    )
    rays = np.zeros((len(f), 4), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        loc = np.repeat(ix, 4)
        rr = r[loc]
        tick = p[loc] + np.tile(np.arange(4), len(ix))

        def point(slot, height, scale, loc=loc, rr=rr, tick=tick):
            k = slot[loc]
            point = z[rr, tick, k, :3].copy()
            amount = duck[rr, tick // 4, k] * (1 - tick % 4 / 4) + duck[rr, (tick + 3) // 4, k] * (tick % 4 / 4)
            point[:, 2] += height - scale * amount
            return point

        eye, body, head = point(j, 64, 18), point(i, 45, 14), point(i, 64, 18)
        rel = body - eye
        off = np.c_[-rel[:, 1], rel[:, 0], np.zeros(len(rel), dtype="f")]
        off *= 12 / np.linalg.norm(off, axis=1, keepdims=True).clip(min=1)
        trace = np.logical_or.reduce([clear(scene, eye, x) for x in (body, head, body + off, body - off)])
        rays[ix] = trace.reshape(-1, 4)
        del mesh, scene, tri
    f["interim"] = rays.any(1)
    ok = (z[r, p - 4, j, 5] > 0) & (z[r, 4 * (t + 2), j, 5] > 0)
    return f[ok & (f.speed < 500) & (f.post_speed < 500) & (f.dist <= 2000)]


def compare(g, level):
    keys = ["seen", "blocked", "pre_fire", "pre_hit", "moving", "prestop", "pre_side", "ct"]
    cols = dict(dist=550, aim=60, speed=85, radial=110, lateral=90, age=48)
    if level >= 1:
        cols.update(prior_speed=85, prior_side=85)
    if level >= 2:
        keys.extend(["source_alive", "after_view", "after_ray", "reverse_view", "late_view", "late_ray"])
    if level >= 3:
        keys.append("shot_ray")
    if level >= 5:
        keys.append("interim")
    if level >= 4:
        keys.append("during")
    a = g[g.angle <= 5]
    b = g[(g.angle > 10) & (g.angle <= 90)]
    x, y = [z[list(cols)].to_numpy() / list(cols.values()) for z in (a, b)]
    pairs = cKDTree(x).sparse_distance_matrix(cKDTree(y), 1, p=np.inf, output_type="ndarray")
    i, j = pairs["i"], pairs["j"]
    ok = a.roundid.to_numpy()[i] != b.roundid.to_numpy()[j]
    for k in keys:
        ok &= a[k].to_numpy()[i] == b[k].to_numpy()[j]
    i, j = i[ok], j[ok]
    left, right, take = set(), set(), []
    for k in np.argsort(np.square(x[i] - y[j]).sum(1)):
        if i[k] not in left and j[k] not in right:
            left.add(i[k])
            right.add(j[k])
            take.append(k)
    return a.iloc[i[take]], b.iloc[j[take]]


def main():
    f = data()
    rows = []
    for split, z in [("all", f), ("scored", f[f.scored]), ("extra", f[~f.scored])]:
        clean = z[z.clean]
        live = clean[clean.both]
        for label, g, level in [
            ("base", clean, 0),
            ("pretrend", clean, 1),
            ("views", clean, 2),
            ("rays", live, 3),
            ("during", live, 4),
            ("fine", live, 5),
            (
                "fine_blocked",
                live[(live.shot_ray == 0) & live.blocked & ~live.after_ray & ~live.late_ray & ~live.interim],
                5,
            ),
            ("blocked", live[(live.shot_ray == 0) & live.blocked & ~live.after_ray & ~live.late_ray], 3),
            ("prior_only", z[z.pre_clean], 2),
            ("allow_damage", z, 2),
        ]:
            a, b = compare(g, level)
            row = dict(split=split, scope=label, n=len(a))
            for col in [
                "post_fire",
                "post_hit",
                "stop",
                "hurt",
                "after_ray",
                "after_view",
                "during",
                "prior_speed",
                "speed",
                "post_speed",
                "post_lateral",
                "aim",
                "dist",
            ]:
                row[col + "_gap"] = a[col].mean() - b[col].mean()
                row[col + "_aligned"] = a[col].mean()
                row[col + "_off"] = b[col].mean()
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bulletview.csv", index=False)
    print(out.iloc[:, :16].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
