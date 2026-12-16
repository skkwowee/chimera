"""Test navigation distances when graph and Euclidean nearest players disagree."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from partner15 import targets
from partnertrees15 import build, fit
from revision15 import windows
from swing15 import DEST, load_forecasts, weights
from territory15 import graph


def geometry(d, h, r):
    ref = json.loads((Path(__file__).resolve().parents[1] / "chimera13/geometry.json").read_text())
    out = np.zeros((len(d), 3, 10, 10), np.float32)
    for name, rows in d.groupby("map"):
        path = Path.home() / ".awpy/navs" / f"de_{name}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref[name]["sha256"]
        tree, paths = graph(path)
        ix = rows.index.to_numpy()
        xyz = h[ix][:, [-1, -3, -9], :, :3]
        error, node = tree.query(xyz)
        route = paths[node[:, :, :, None], node[:, :, None, :]]
        direct = np.linalg.norm(xyz[:, :, :, None] - xyz[:, :, None, :], axis=-1)
        ok = np.isfinite(route) & (error[:, :, :, None] < 180) & (error[:, :, None, :] < 180)
        out[ix] = np.where(ok, np.maximum(route, direct), direct)
        print("geometry", name, flush=True)
    same = np.arange(10)[:, None] // 5 == np.arange(10)[None] // 5
    alive = h[:, [-1, -3, -9]][..., 5] > 0
    for col, mask in [(0, same & ~np.eye(10, dtype=bool)), (2, ~same)]:
        nearest = np.where(mask & alive[:, :, None, :], out / 1500, 5).min(-1).clip(max=3) * alive
        np.testing.assert_allclose(nearest, r[:, [-1, -3, -9]][..., col], atol=1e-5)
    return out


def extend(route, h, r, d, eligible, later):
    ix, x, _ = build(h, r, d, eligible, later)
    i, s, a, b = ix
    key = (i * 2 + s) * 10 + a

    def block(dist):
        best = np.full(len(d) * 20, np.inf)
        np.minimum.at(best, key, dist[:, 0])
        return np.column_stack([dist[:, 0], dist[:, 0] - best[key], dist[:, 0] - dist[:, 1], dist[:, 0] - dist[:, 2]])

    direct = np.linalg.norm(
        h[i[:, None], [-1, -3, -9], a[:, None], :3] - h[i[:, None], [-1, -3, -9], b[:, None], :3], axis=-1
    )
    path = route[i, :, a, b]
    assert np.all(path + 1e-3 >= direct)
    z = np.column_stack([x, block(direct), block(path)]).astype(np.float32)
    return ix, z, {"base": x.shape[1], "history": x.shape[1] + 4, "route": z.shape[1]}


def main(train, route_target=False):
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    first, _ = windows(d, h)
    route = geometry(d, h, r)
    study = "partnerwalk" if route_target else "partnerpath"
    rows = []
    prev = first
    for steps, source in enumerate(("partner", "partnerlong", "partnerfar"), 1):
        if steps > 1:
            prev = np.where(prev >= 0, first[prev], -1)
        prefix = f"{study}{steps}"
        eligible, now, later = targets(h, prev)
        if route_target:
            _, _, later = targets(h, prev, route[:, 0])
            xyz = h[:, -1, :, :3]
            gap = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=-1)
            now = np.where(eligible, gap[:, None], np.inf).argmin(-1)
        if train:
            fit(d, h, r, prev, eligible, later, n, prefix, lambda *args: extend(route, *args))
        stable = np.zeros(n, bool)
        end = np.flatnonzero(prev[:n] >= 0)
        start = prev[end]
        live = h[:n, -1, :, 5] > 0
        stable[start] = (live[start] == live[end]).all(-1)
        closest = np.where(eligible[:n], route[:n, None, 0], np.inf).argmin(-1)
        for suffix in ("", "maps"):
            prob = {k: np.load(DEST / f"{prefix}{suffix}-local-{k}.npy") for k in ("base", "history", "route")}
            if not route_target:
                np.testing.assert_allclose(
                    prob["base"], np.load(DEST / f"{source}{suffix}-local-context.npy"), atol=1e-6
                )
            for side, label in enumerate(("team", "opponents")):
                t = later[:n, side]
                valid = (t >= 0) & stable[:, None]
                for v in prob.values():
                    q = v[:, side][valid]
                    np.testing.assert_allclose(q.sum(-1), 1, atol=1e-6)
                    assert (q[~eligible[:n, side][valid]] == 0).all()
                disagree = closest[:, side] != now[:n, side]
                errors = {k: ((v[:, side] - np.eye(10)[t.clip(min=0)]) ** 2).sum(-1) for k, v in prob.items()}
                for group, mask in dict(stable=valid, disagree=valid & disagree, agree=valid & ~disagree).items():
                    count = mask.sum(1)
                    ix = count > 0
                    frame = dev[ix]
                    w = weights(frame)

                    def avg(v, mask=mask, ix=ix, count=count):
                        return (v * mask).sum(1)[ix] / count[ix]

                    for ctrl in ("base", "history"):
                        old, new = avg(errors[ctrl]), avg(errors["route"])
                        rows.append(
                            dict(
                                split=suffix or "teams",
                                seconds=steps * 5,
                                side=label,
                                group=group,
                                control=ctrl,
                                windows=len(frame),
                                players=count.sum(),
                                direct_hit=w @ avg(t == now[:n, side]),
                                route_hit=w @ avg(t == closest[:, side]),
                                reference=w @ old,
                                brier=w @ new,
                                **interval(frame, w, old - new),
                            )
                        )
        table = pd.DataFrame(rows)
        table.to_csv(DEST / f"{study}.csv", index=False)
        print(table.query("seconds==@steps*5 and control=='history' and split=='maps'").round(5).to_string(index=False))


if __name__ == "__main__":
    main("--fit" in sys.argv, "--route-target" in sys.argv)
