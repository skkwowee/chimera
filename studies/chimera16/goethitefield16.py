"""Goethite. Which pairs would still cover the contested approaches?

Rebuild Braunite geometry from the pause. For each site, encode a point
by the set of allies who cover it and the rivals in reach or with a
sightline there. Sum weights into a 32-by-32 table of bitmasks. Cross
all own and opposing loss masks to count only points retaining at least
two observers and at least one threat. This is a static scenario, not
a simulation. Verify the empty loss set against Braunite Pair.

Surviving allies keep their current gaze and flash status. Smoke,
route distances and approach weights are frozen before any branch.
Store the signed change in log odds for each of the 1,024 possible
sets. No actual future pose or casualty is used. Development only.
"""

import json
import time
from pathlib import Path

import numpy as np
from braunitebridge16 import reserves
from braunitestage16 import CACHE
from braunitevalue16 import (
    TriangleMesh,
    clear,
    clouds,
    development,
    dijkstra,
    graph,
    locations,
    norm,
    obscured,
    rotate,
    rtcore_scene,
    sample,
    sites,
)
from phosgenitevalue16 import SIGN

FILE = CACHE / "goethitefield-grid-local.npz"
BITS = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype("f")
COUNT = (1 - BITS) @ BITS.T
ALLY = (COUNT >= 2).astype("f")
RIVAL = (COUNT >= 1).astype("f")


def table(obs, foe):
    code = 1 << np.arange(5)
    a = (obs * code[None, :, None]).sum(1)
    b = (foe * code[None, :, None]).sum(1)
    t = np.arange(len(a))[:, None] * 1024 + 32 * a + b
    return np.bincount(t.ravel(), minlength=len(a) * 1024).reshape(-1, 32, 32).astype("f")


def grid(z, frame, p):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    smoke = clouds(frame.assign(seconds=z["sec"]))
    x = z["x"][:, 0]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    yaw = np.deg2rad(x[:, :, 3])
    gaze = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    live = z["live"]
    peer = rotate(live)
    prev = np.deg2rad(z["x"][:, 3, :, 3])
    old = np.stack([np.cos(prev), np.sin(prev)], axis=-1)
    colleague = gaze[np.arange(len(gaze))[:, None], peer]
    main = np.zeros((len(x), 32, 32), "f")
    static = {}
    shares = np.zeros_like(live, dtype=float)
    for name, idx in frame.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        nodes = tree.data
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k, area in enumerate(sites(name, nodes, meta["de_" + name])):
            pick = locations(adj, nodes, area)
            paths = dijkstra(adj.T, indices=pick).T.astype("f")
            spots = nodes[pick].astype("f")
            for lo in range(0, len(idx), 1024):
                ix = idx[lo : lo + 1024]
                poses = x[ix, :, :3]
                err, ids = tree.query(poses)
                prox = paths[ids]
                diff = spots - poses[:, :, None, :]
                direct = norm(diff)
                route = np.where((err < 180)[:, :, None] & np.isfinite(prox), np.maximum(prox, direct), direct)
                r, j, u = np.where((direct < 1900) & live[ix, :, None])
                start = eye[ix[r], j]
                target = spots[u] + [0, 0, 45]
                line = np.zeros_like(direct, bool)
                ok = clear(scene, start, target)
                raw_line = line.copy()
                raw_line[r, j, u] = ok
                good = np.flatnonzero(ok)
                ok[good] &= ~obscured(smoke, ix[r[good]], start[good], target[good])
                line[r, j, u] = ok
                toward = diff[:, :, :, :2] / norm(diff[:, :, :, :2])[..., None].clip(1.0)
                bearing = (toward * gaze[ix, :, None, :]).sum(3)
                able = line & (x[ix, :, 14, None] <= 0)
                view = able & (bearing > 0.64)
                back = able & (bearing < -0.64)
                swapped = (toward * colleague[ix, :, None, :]).sum(3)
                lagged = (toward * old[ix, :, None, :]).sum(3)
                share = able & (swapped > 0.64)
                oldcone = able & (lagged > 0.64)
                full = raw_line & (bearing > 0.64) & (x[ix, :, 14, None] <= 0)
                near = (route < 550) & live[ix, :, None]
                mix = (p[ix] if k == 0 else 1 - p[ix]) * abs(2 * p[ix] - 1)
                for team in (0, 1):
                    s = slice(team * 5, team * 5 + 5)
                    r = slice((1 - team) * 5, (1 - team) * 5 + 5)
                    scale = (1 - 2 * team) * mix / len(pick)
                    for tag, h, b in [
                        ("pair", view, bearing),
                        ("earlier", oldcone, lagged),
                        ("wrong", share, swapped),
                        ("reverse", back, -bearing),
                        ("clear", full, bearing),
                    ]:
                        ok = able if tag != "clear" else raw_line & (x[ix, :, 14, None] <= 0)
                        narrow = h[:, s] & (b[:, s] > 0.92)
                        broad = ok[:, s] & (b[:, s] > 0.15)
                        opponent = near[:, r] | h[:, r]
                        a = np.zeros(len(ix))
                        entries = [
                            (h[:, s], near[:, r], 0.8),
                            (narrow, near[:, r], 1.5),
                            (narrow, opponent, 1.0),
                            (broad, opponent, 1.0),
                        ]
                        for views, foe, weight in entries:
                            n = views.sum(1)
                            good = (n >= 2) & foe.any(1)
                            a += weight * good.sum(1)
                            if tag == "pair":
                                count = table(views, foe)
                                livegrid = (ALLY @ count) @ RIVAL.T
                                np.testing.assert_array_equal(livegrid[:, 0, 0], good.sum(1))
                                if team == 0:
                                    livegrid = livegrid.transpose(0, 2, 1)
                                main[ix] += livegrid * (weight * scale[:, None, None])
                                credit = good * weight / n.clip(1)
                                shares[ix, s] += (views * credit[:, None]).sum(2) * scale[:, None]
                        if tag not in static:
                            static[tag] = np.zeros(len(x))
                        static[tag][ix] += scale * a
        del mesh, scene, tri
    v = main.reshape(len(x), 1024)
    np.testing.assert_allclose(v[:, 0], static["pair"], atol=2.0e-6)
    np.testing.assert_allclose(shares.sum(1), static["pair"], atol=2.0e-6)
    assert (v[:, 31] == 0).all() and (v[:, 992] == 0).all()
    assert (shares * SIGN >= 0).all()
    return v, static, shares


def run():
    start = time.monotonic()
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    p = reserves(z)[3]
    v, base, share = grid(z, frame, p)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FILE, **{k: z[k] for k in ("r", "tick")}, **base, share=share, grid=v)
    print("readings", len(v), "nonzero", np.count_nonzero(v[:, 0]), "seconds", time.monotonic() - start)


if __name__ == "__main__":
    run()
