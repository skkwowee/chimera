"""Lavender. Compare at identical held Jasmine Finish odds.
Collapse the 151 paths back to Kalmia's 46 classes and check
against the previous Deadline forecast. For the expanded problem
neutralize CT identity by rotation and equal shares. Development only.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from kalmiamix16 import reprice as standard
from kalmiapath16 import path
from kalmiascore16 import rate as reduced
from kalmiascore16 import read as prior
from lavendernet16 import OUT, SPLITS, data
from lavenderscore16 import bootstrap, decode, development, panels, rate, read

T = np.r_[np.arange(150) % 5 >= 3, True]


def reprice(q, prob):
    old = q[:, T].sum(1)
    new = np.where(T[None], prob[:, None], 1 - prob[:, None])
    share = np.where(T[None], old[:, None], q[:, ~T].sum(1, keepdims=True))
    assert share.min() > 0
    joint = q * new / share
    np.testing.assert_allclose(joint[:, T].sum(1), prob, atol=1.0e-10)
    np.testing.assert_allclose(joint.sum(1), 1, atol=1.0e-10)
    return joint


def main():
    z = data()
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        i, deadline = prior(z, s, "deadline", path)
        post = panels(z, i)
        b = post["kill"]
        j = i[b]
        with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
            u = z["idx"][j]
            slot = np.searchsorted(f["idx"], u)
            np.testing.assert_array_equal(f["idx"][slot], u)
            prob = f["finish"][slot]

        def aggregate(dist, j=j, prob=prob, deadline=deadline, b=b):
            return reduced(
                z,
                j,
                dict(
                    dist=dist,
                    p=dist[:, :45].reshape(-1, 5, 3, 3),
                    win=prob,
                    act=deadline["act"][b],
                    derived=1 - dist[:, :45].reshape(-1, 15, 3)[:, :, :2].sum((1, 2)),
                ),
            )["full"]

        for key in ("condition", "parallel", "joint"):
            idx, p = read(z, s, key)
            np.testing.assert_array_equal(i, idx)
            q = p["dist"][b]
            moves = dict(raw=q, common=reprice(q, prob))
            if key == "condition":
                live = z["live"][j]
                w = live[:, 5:] / live[:, 5:].sum(1, keepdims=True)
                neutral = moves["common"].copy()
                mass = neutral[:, :150].reshape(-1, 5, 30)
                r = np.arange(len(b))[:, None]
                alt = mass[r, rotate(live)[:, 5:] - 5] * live[:, 5:, None]
                moves["rotate"] = np.c_[alt.reshape(-1, 150), neutral[:, 150]]
                even = w[:, :, None] * mass.sum(1, keepdims=True)
                moves["equal"] = np.c_[even.reshape(-1, 150), neutral[:, 150]]
            for policy, m in moves.items():
                np.testing.assert_allclose(m.sum(1), 1, atol=1.0e-8)
                model = decode(m, p["act"][b], p["win"][b])
                assert not model["p"][~z["live"][j, 5:]].any()
                scores = rate(z, j, model)
                block = model["p"].sum(3)
                small = np.stack([block[..., 0], block[..., 1] + block[..., 2], block[..., 3] + block[..., 4]], -1)
                scores["reduced"] = aggregate(np.c_[small.reshape(-1, 45), m[:, 150]])
                pool[key + "_" + policy] = scores
        orig = deadline["dist"][b]
        pool["deadline_common"] = {"reduced": aggregate(standard(orig, prob))}
        pool["deadline_raw"] = {"reduced": aggregate(orig)}
        tests = [
            ("condition_common", k)
            for k in (
                "condition_raw",
                "parallel_common",
                "joint_common",
                "condition_rotate",
                "condition_equal",
                "deadline_common",
            )
        ]
        tests.extend([("condition_raw", "deadline_raw"), ("joint_common", "deadline_common")])
        for label in ("kill", "first", "multiple", "late"):
            group = np.flatnonzero(np.isin(b, post[label]))
            stat = bootstrap(d, z["r"][j[group]])
            for model, ref in tests:
                for task in ("full", "person", "time", "hold", "pressure", "short_under", "reduced"):
                    if label != "kill" and task not in ("full", "person", "reduced"):
                        continue
                    if task not in pool[ref]:
                        continue
                    old = pool[ref][task][group]
                    new = pool[model][task][group]
                    rows.append(
                        dict(
                            split=s,
                            scope=label,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(group),
                            base=old.mean(),
                            score=new.mean(),
                            **stat(old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "lavendermix.csv", index=False, float_format="%.10f")
    print(table.query('split=="strict" and scope=="kill" and task=="full"').to_string(index=False))


if __name__ == "__main__":
    main()
