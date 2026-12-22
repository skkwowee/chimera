"""Schefferite stride. Can the next opening be forecast from movement?

Spectator development only. Same 6,936 post-kill misses as Schefferite.
Static is Both. Step adds its smoke-adjusted lines extrapolated 16 and
32 ticks from the latest pose using only the preceding observed stride.
Freeze stance, heading, alignment weights and smoke. Ignore strides
over five units per tick. Hold position if the projected eye or torso
path over one unit crosses the static mesh. No hull, acceleration or
dynamic occlusion. Missing history gives no motion. Reverse negates
both strides. Actor and Rival move just the shooter or just opponents.
Rotate cycles projected visibility among living rivals, keeping counts.
All controls refit. Lag uses earlier visibility with current geometry.

Use Johannsenite joint predictions for killing another opponent and
dying through 64 ticks after the miss or round end. Report summed joint
Brier and marginal losses. Price predicts actor-side victory by integrating
over all four predicted states using training-only conditional resource
prices. Direct uses Step inputs. Positive differences favor the second
model. First is earliest eligible miss per round. Strict omits teams,
event and map. Teams allows same map. Maps excludes only map. Intervals
resample series with forecasts fixed. Exploratory associations only,
without measuring perception, intention or causation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from johannsenitecue16 import development, e, g, inputs, m, p, position
from schefferitecue16 import poses
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def clouds_at(b, start, delay):
    f = b["frame"].copy()
    f["seconds"] = (b["t"] - delay - start) / 64
    return clouds(f)


def rays(b, x, past, rival, start):
    stride = (x[:, :, :3] - past[:, :, :3]) / b["pose_lag"].clip(1)[:, None, None]
    stride[np.linalg.norm(stride, axis=2) > 5] = 0
    moved = [x[:, :, :3] + dt * stride for dt in [16, 32, -16, -32]]
    actor = (np.arange(10)[None, :] == b["actor"][:, None])[:, :, None]
    moved = [
        *moved,
        *[x[:, :, :3] + dt * stride * actor for dt in [16, 32]],
        *[x[:, :, :3] + dt * stride * (~actor) for dt in [16, 32]],
    ]
    eye = np.stack([x[:, :, :3], past[:, :, :3]] + moved, axis=0).astype("f")
    body = eye.copy()
    crouch = np.stack([x[:, :, 11], past[:, :, 11]] + [x[:, :, 11]] * 8, axis=0)
    eye[:, :, :, 2] += 64 - 18 * crouch
    body[:, :, :, 2] += 45 - 14 * crouch
    current = clouds_at(b, start, 0)
    earlier = clouds_at(b, start, b["pose_age"] + b["pose_lag"])
    n = len(x)
    result = np.zeros((11, n, 10, 4), bool)
    for name, ix in b["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, u = np.where(rival[ix])
        r = ix[row]
        actor = b["actor"][r]
        for h, bank in enumerate(
            (current, earlier, current, current, current, current, current, current, current, current)
        ):
            if h >= 2:
                z, q = np.where(np.linalg.norm(eye[h, ix] - eye[0, ix], axis=2) > 1)
                times = ix[z]
                valid = clear(scene, eye[0, times, q], eye[h, times, q]) & clear(
                    scene, body[0, times, q], body[h, times, q]
                )
                v, w = times[~valid], q[~valid]
                eye[h, v, w] = eye[0, v, w]
                body[h, v, w] = body[0, v, w]
            src = eye[h, r, u]
            dst = body[h, r, actor]
            delta = dst - src
            offset = np.stack([-delta[:, 1], delta[:, 0], np.zeros(len(r), "f")], axis=1)
            offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(1)
            for col, end in enumerate((dst, eye[h, r, actor], dst + offset, dst - offset)):
                opened = clear(scene, src, end)
                if h == 0:
                    result[0, r, u, col] = opened
                result[h + 1, r, u, col] = opened & ~obscured(bank, r, src, end)
        del mesh, scene, tri
    result[2, ~b["ok"]] = result[1, ~b["ok"]]
    assert not np.any(result[1] & ~result[0])
    return result


def dataset(b):
    ref = inputs(b)
    x, past, rival, start = poses(b)
    wall, current, prior, short, long, back, far, actor1, actor2, rival1, rival2 = rays(b, x, past, rival, start)
    u = b["actor"]
    n = len(u)
    ids = np.arange(n)
    pos, view = position(x[:, None], 0)
    vector = pos[ids, u, None, :] - pos
    vector[:, :, 2] -= 16
    dist = np.linalg.norm(vector, axis=2).clip(1)
    deg = np.degrees(np.arccos(((vector * view).sum(2) / dist).clip(-1, 1)))
    danger = np.exp(-deg / 6)
    # Johannsenite proximity uses the shooter's offset to the rival.
    reverse = pos - pos[ids, u, None, :]
    reverse[:, :, 2] -= 16
    close = np.exp(-np.linalg.norm(reverse, axis=2).clip(1) / 700)
    rate = danger * close

    def best(v):
        return np.where(rival, v, 0).max(1)

    np.testing.assert_allclose(best(rate), ref["near"][:, -1], rtol=1e-5)

    count = rival.sum(1)
    order = np.argsort(~rival, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    peer = order[ids[:, None], (rank - 1) % count[:, None].clip(1)]

    def rotate(z):
        swapped = z[ids[:, None], peer] & rival[:, :, None]
        np.testing.assert_array_equal(swapped.sum(1), z.sum(1))
        return swapped

    def lane(lines):
        opened = lines.any(2)
        return np.c_[
            opened.sum(1), best(close * opened), best(danger * opened), best(rate * opened), best(rate * lines.mean(2))
        ]

    base = np.c_[ref["paired"], lane(wall), lane(current)]

    def add(a, c):
        return np.c_[base, lane(a), lane(c)]

    b["opening"] = ((short.any(2) | long.any(2)) & ~current.any(2)).any(1)
    return dict(
        static=base,
        step=add(short, long),
        reverse=add(back, far),
        rotate=add(rotate(short), rotate(long)),
        actor=add(actor1, actor2),
        rival=add(rival1, rival2),
        lag=np.c_[base, lane(prior)],
    )


def fit(b, forms, cv, wide):
    y = b["y"]
    core = b["forms"]["resources"]
    flags = y[:, 2:4] * 4
    bank = {}
    for tr, te in zip(*cv, strict=True):
        x, std = m.transform(core, tr)
        coef = m.logistic(np.c_[x, flags[tr]], y[tr, 4], penalty=120)
        s = std(core[te]) @ coef[:-2]
        prices = m.expit(s[:, None] + 4 * np.array([0.0, coef[-2], coef[-1], coef[-2:].sum()]))
        for name, f in forms.items():
            if not wide and name not in ("static", "step", "reverse"):
                continue
            x, std = m.transform(f, tr)
            xx = std(f[te])
            kill = m.expit(xx @ m.logistic(x, y[tr, 2], penalty=120))
            beta = m.logistic(np.c_[x, y[tr, 2] * 24], y[tr, 3], penalty=120)
            d = xx @ beta[:-1]
            joint = p.joint(kill, m.expit(d), m.expit(d + 24 * beta[-1]))
            np.testing.assert_allclose(joint.sum(1), 1)
            price = (joint * prices).sum(1)
            bank.setdefault(name, np.full((len(y), 4), np.nan))[te] = np.c_[
                ((joint - b["classes"][te]) ** 2).sum(1),
                (kill - y[te, 2]) ** 2,
                (joint[:, 2:].sum(1) - y[te, 3]) ** 2,
                (price - y[te, 4]) ** 2,
            ]
            if name == "step":
                direct = m.expit(xx @ m.logistic(x, y[tr, 4], penalty=120))
                bank.setdefault("direct", np.full((len(y), 1), np.nan))[te, 0] = (direct - y[te, 4]) ** 2
    assert all(np.isfinite(z).all() for z in bank.values())
    return bank


def main():
    d = development()[0]
    b = p.sample(d)
    forms = dataset(b)
    rows = []
    ids = np.arange(len(b["r"]))
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        loss = fit(b, forms, cv, split == "strict")
        for scope, idx in dict(all=ids, first=e.first(b, ids), opening=np.flatnonzero(b["opening"])).items():
            for name, val in loss.items():
                if name in ("direct", "step"):
                    continue
                g.summarize(
                    rows,
                    b["frame"].iloc[idx],
                    "score",
                    split,
                    scope,
                    name + "_vs_step",
                    ["joint", "kill", "death", "price"],
                    val[idx],
                    loss["step"][idx],
                )
            g.summarize(
                rows,
                b["frame"].iloc[idx],
                "win",
                split,
                scope,
                "direct_vs_step",
                ["price"],
                loss["direct"][idx],
                loss["step"][idx, 3:4],
            )
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "schefferitestride.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
