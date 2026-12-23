"""Can a current opponent see a possible approach? Sample one
shortest directed nav path per live player and site. Use up to three
nav centers ahead. Look from current enemy eyes at standing torsos.
This is a map proxy, not a reconstructed trajectory or perception.
If already in the site use current position. Missing routes do not
count as exposed or safe in the gate estimates.
"""

import json
from pathlib import Path

import numpy as np
from crocoiteaidcover16 import TriangleMesh, clear, clouds, eye, obscured, rtcore_scene
from crocoiteaidnet16 import ROOT, development, sample
from gapradar16 import sites
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra

FILE = ROOT / "crocoitec4path-lanes-local.npz"


def build(z, d):
    a = Path.home() / ".awpy"
    config = json.loads((a / "maps/map-data.json").read_text())
    meta = d.iloc[z["r"]].reset_index(drop=True)
    meta["seconds"] = (z["t"] - z["start"]) / 64
    sm = clouds(meta)
    pose = z["x"][:, 2]
    eyes = eye(pose)
    yaw, pitch = np.deg2rad(pose[:, :, 3:5]).transpose(2, 0, 1)
    gaze = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    valid = np.zeros((len(pose), 10, 2), bool)
    ray = np.zeros((*valid.shape, 3, 10), bool)
    cone = np.zeros_like(ray, dtype="f")
    raw = np.zeros_like(ray)
    live = z["live"]
    for name, ids in meta.groupby("map").indices.items():
        tree, adj = graph(a / "navs" / f"de_{name}.json")
        tri = np.fromfile(a / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        err, node = tree.query(pose[ids, :, :3])
        for s, roots in enumerate(sites(name, tree.data, config["de_" + name])):
            dist, pred, _ = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
            ok = live[ids] & (err < 180) & np.isfinite(dist[node])
            valid[ids, :, s] = ok
            row, u, v = np.where(
                ok[:, :, None] & live[ids, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
            )
            b = ids[row]
            start = eyes[b, v]
            cur = node.copy()
            for j, offset in enumerate((150, 350, 600)):
                for _ in range(128):
                    move = ok & (pred[cur] >= 0) & (dist[node] < dist[cur] + offset)
                    if not move.any():
                        break
                    cur[move] = pred[cur[move]]
                else:
                    raise ValueError("route too long")
                end = tree.data[cur[row, u]].astype("f")
                inside = dist[node[row, u]] == 0
                end[inside] = pose[b[inside], u[inside], :3]
                end[:, 2] += 45
                view = clear(scene, start, end)
                raw[b, u, s, j, v] = view
                loc = np.flatnonzero(view)
                view[loc] &= ~obscured(sm, b[loc], start[loc], end[loc])
                ray[b, u, s, j, v] = view
                dv = end - start
                dot = (gaze[b, v] * dv).sum(1) / np.linalg.norm(dv, axis=1).clip(1)
                cone[b, u, s, j, v] = np.exp(-np.arccos(dot.clip(-1, 1)) / 0.3)
        del mesh, scene, tri
        print(name, flush=True)
    return dict(valid=valid, ray=ray, raw=raw, cone=cone)


def main():
    z = sample()
    out = build(z, development()[0])
    np.savez(FILE, **{k: z[k] for k in ("r", "t", "i", "j")}, **out)
    print("valid", out["valid"].sum() / (2 * z["live"].sum()), "seen", out["ray"].sum())


if __name__ == "__main__":
    main()
