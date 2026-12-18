"""Value approach paths and guard angles to an unresolved drop's origin."""

from pathlib import Path

import numpy as np
import pandas as pd
from forkangle16 import Angles
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from pairpaths16 import graph
from plantvalue16 import future_plant
from risknav16 import centers, masks
from scipy.sparse.csgraph import dijkstra
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def geometry(d, h, z):
    ix = z.row.to_numpy()
    df = d.iloc[ix].reset_index(drop=True)
    xyz = z[["x", "y", "z"]].to_numpy()
    x = h[ix, -3::2]
    scope = np.load(DEST / "observed_local.npy", mmap_mode="r")[ix, -3::2, :, 2] > 0
    flash = np.load(OUT / "pastview-local.npz")["flash"][ix, -3::2] > 0
    smoke = [centers(df.assign(seconds=df.seconds - t), x) for t in (1, 0)]
    line = np.linalg.norm(x[:, :, :, :3] - xyz[:, None, None], axis=3)
    route = line.copy()
    sight = np.zeros((len(ix), 2, 10, 3), bool)
    for name, ids in df.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        angles = Angles(name, tree)
        err, goal = tree.query(xyz[ids])
        near, nodes = tree.query(x[ids, :, :, :3])
        cost = dijkstra(adj.T, indices=np.unique(goal))
        path = cost[np.searchsorted(np.unique(goal), goal)[:, None, None], nodes]
        ok = (err[:, None, None] < 180) & (near < 180) & np.isfinite(path)
        route[ids] = np.where(ok, np.maximum(line[ids], path), line[ids])
        for r in ids:
            for k in (0, 1):
                # Sight of a player at the dropper position, not visibility of the C4 model.
                view = masks(angles.scene, x[r, k], xyz[r : r + 1], scope[r, k], smoke[k][r])
                sight[r, k] = np.stack(view, 2)[:, 0]
                sight[r, k, :, 1:] &= ~flash[r, k, :, None]
        del angles
    np.savez(OUT / "groundguard-local.npz", ix=ix, line=line, route=route, sight=sight)


def design(d, h, z):
    ix = z.row.to_numpy()
    g = np.load(OUT / "groundguard-local.npz")
    np.testing.assert_array_equal(ix, g["ix"])
    live = h[ix, -1, :, 5] > 0
    death = z.death.to_numpy()
    age = z.age.to_numpy()
    state = np.c_[context(d, h)[0][ix], death, np.log1p(age), age < 2]

    def pool(v):
        a = (v * live).reshape(-1, 2, 5)
        return np.c_[a.sum(2), a.max(2)]

    def access(dist):
        near = np.exp(-dist[:, -1] / 700)
        best = np.where(live, dist[:, -1], 5000).reshape(-1, 2, 5).min(2).clip(0, 5000)
        return np.c_[state, pool(near), best / 1000, death[:, None] * best / 1000]

    route = g["route"]
    base = access(route)
    near = np.exp(-route[:, -1] / 700)
    move = ((route[:, 0] - route[:, 1]) / 250).clip(-1, 1)
    peer = peer_index(live)
    row = np.arange(len(ix))[:, None]

    def motion(v):
        return np.c_[base, pool(v), pool(v * near), pool(v * near * death[:, None])]

    model = motion(move)

    def guard(k, side=None):
        seen = g["sight"][:, :, :, k]
        if side is not None:
            seen = seen & (np.arange(10) // 5 == side)
        now = seen[:, 1]
        held = now & seen[:, 0] & (age[:, None] >= 1)
        return np.c_[model, pool(now), pool(held), pool(now * near), pool(now * death[:, None])]

    return dict(
        state=state,
        line=access(g["line"]),
        route=base,
        move=model,
        peer=motion(move[row, peer]),
        watch=guard(1),
        attack=guard(1, 0),
        defense=guard(1, 1),
        wall=guard(0),
        turn=guard(2),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    z = pd.read_pickle(OUT / "groundclock-local.pkl")
    ix = z.row.to_numpy()
    geometry(d, h, z)
    fields = design(d, h, z)
    wait = np.load(OUT / "groundwait-local.npy")
    pickup = (wait > 0) & (wait <= 320)
    plant = (np.load(OUT / "objective-labels-local.npy")[:, :, 0].any(1) | future_plant(d).astype(bool))[ix]
    win = d.win.to_numpy()[ix]
    test = ix[ix < len(dev)]
    n = len(test)
    np.testing.assert_array_equal(ix[:n], test)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        parts = [
            (np.flatnonzero(np.isin(ix, tr)), np.flatnonzero(np.isin(ix, te)))
            for _, _, tr, te in folds(d, split == "maps")
        ]
        for task, y in [("pickup", pickup), ("plant", plant), ("win", win)]:
            preds = {k: np.full(n, np.nan) for k in fields}
            for tr, te in parts:
                if not len(te):
                    continue
                for key, x in fields.items():
                    preds[key][te] = (
                        LogisticRegression(C=0.25, max_iter=400).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
                    )
            for key, control in [
                ("line", "state"),
                ("route", "line"),
                ("move", "route"),
                ("move", "peer"),
                ("watch", "move"),
                ("watch", "attack"),
                ("watch", "defense"),
                ("attack", "move"),
                ("defense", "move"),
                ("watch", "wall"),
                ("watch", "turn"),
                ("watch", "state"),
            ]:
                for adjust in [False, True] if task == "win" else [False]:
                    if adjust:
                        frame = dev
                        before = ref
                        after = ref.copy()
                        after[test] = (ref[test] + 0.5 * (preds[key] - preds[control])).clip(0, 1)
                        target = dev.win.to_numpy()
                    else:
                        frame = dev.iloc[test]
                        before, after = preds[control], preds[key]
                        target = y[:n]
                    w = weights(frame)
                    a = (before - target) ** 2
                    b = (after - target) ** 2
                    rows.append(
                        dict(
                            split=split,
                            task="adjust" if adjust else task,
                            model=key,
                            control=control,
                            n=len(frame),
                            positive=int(target.sum()),
                            baseline=w @ a,
                            brier=w @ b,
                            ece=score(after, target, w)["ece"],
                            **interval(frame, w, a - b),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "groundguard.csv", index=False)


if __name__ == "__main__":
    main()
