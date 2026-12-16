"""Does staying connected through intermediate teammates change the value of regrouping?"""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from markshift15 import update
from revision15 import windows
from sklearn.linear_model import LogisticRegression
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights


def cohesion(p):
    xyz = p.reshape(-1, 2, 5, 3)
    gap = np.linalg.norm(xyz[:, :, :, None] - xyz[:, :, None], axis=-1)
    bridge = gap.copy()
    for j in range(5):
        bridge = np.minimum(bridge, np.maximum(bridge[:, :, :, j, None], bridge[:, :, None, j, :]))
    assert (bridge <= gap).all()
    near = np.linalg.norm(xyz[:, :, :, None] - xyz[:, ::-1, None], axis=-1).min(-1)

    def support(z):
        return (np.exp(-z / 650).sum(-1) - 1) / 4

    return support(gap), support(bridge), np.exp(-near / 650)


def features(h):
    old, now = [cohesion(h[:, j, :, :3]) for j in (6, -1)]

    def summary(z):
        return np.column_stack([z.mean(2), z.min(2), z.max(2)])

    def movement(j):
        delta = now[j] - old[j]
        return np.column_stack([summary(delta), abs(delta).mean(2)])

    direct = np.column_stack([summary(now[0]), summary(now[2]), movement(0), movement(2)])
    static = summary(now[1] - now[0])
    change = movement(1)

    def connect(r):
        return np.column_stack([summary((now[1] - old[1]) * r), summary((now[1] - now[0]) * r)])

    return direct, static, change, connect(now[2]), connect(np.roll(now[2], 1, axis=2))


def main(builder=None, study="regroup"):
    d, h, _, dev, m, x = inputs()
    n = len(dev)
    _, groups = windows(d, h)
    full = groups["ten"]
    base = m["candidate"]["win"][:, 1].astype(float)
    y = d.win.to_numpy()
    direct, static, change, linked, peer = features(h) if builder is None else builder(d, h)
    controls = np.column_stack([x, direct])
    extras = dict(
        static=static,
        change=np.c_[static, change],
        linked=np.c_[static, change, linked],
        peer=np.c_[static, change, peer],
    )
    rows = []
    for split in ("teams", "maps"):
        shifts = {key: np.zeros(n) for key in extras}
        raw = {key: np.zeros(n) for key in ["direct", *extras]}
        seen = np.zeros(n, int)
        for fold in range(8):
            tr, te = partition(d, fold)
            for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                a = tr[full[tr] & ~same[tr]]
                b = te[full[te] & (same[te] if name else True)]
                if len(b) == 0:
                    continue
                seen[b] += 1
                wt = round_weights(d.iloc[a])

                def scale(z, a=a, b=b):
                    return ((z[np.r_[a, b]] - z[a].mean(0)) / z[a].std(0).clip(min=1e-4)).clip(-6, 6)

                core = scale(controls)
                for key, z in [("direct", None), *extras.items()]:
                    design = core if z is None else np.c_[core, 0.25 * scale(z)]
                    model = LogisticRegression(C=0.005, max_iter=500).fit(
                        design[: len(a)], y[a], sample_weight=wt / wt.mean()
                    )
                    raw[key][b] = model.predict_proba(design[len(a) :])[:, 1]
                    logit = model.decision_function(design[len(a) :])
                    if z is None:
                        ref = logit
                    else:
                        shifts[key][b] = logit - ref
        np.testing.assert_array_equal(seen, full[:n])
        corrected = {"direct": base, **{k: update(base, v, "win") for k, v in shifts.items()}}
        np.savez(DEST / f"{study}-local-{split}.npz", **raw, **{"offset_" + k: v for k, v in corrected.items()})
        for group in ("ten", "quiet"):
            mask = groups[group][:n]
            frame = dev[mask]
            w = weights(frame)
            for method, values in [("raw", raw), ("offset", corrected)]:
                loss = {key: (v[mask] - y[:n][mask]) ** 2 for key, v in values.items()}
                for ctrl, key in [
                    ("direct", "static"),
                    ("static", "change"),
                    ("change", "linked"),
                    ("peer", "linked"),
                    ("direct", "linked"),
                ]:
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            method=method,
                            control=ctrl,
                            recipe=key,
                            windows=len(frame),
                            reference=w @ loss[ctrl],
                            brier=w @ loss[key],
                            **interval(frame, w, loss[ctrl] - loss[key]),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / f"{study}.csv", index=False)
    print(table.query("group=='quiet' and recipe=='linked'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
