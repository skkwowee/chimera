"""Kalmia. Reweight the complete touch law to match Jasmine Finish.
Do differences between tactical models survive common winner pricing?
Transfer each model's probabilities conditional on each winner. Recombine
at held Finish odds. No training on held games. Controls rotate the CT
names (within the living roster) or assign all CTs equal shares of each
path while keeping event and time probabilities unchanged. This audit
was designed after seeing the results for Deadline and Direct.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from kalmianet16 import OUT, SPLITS, data
from kalmianet16 import path as base
from kalmiapath16 import path
from kalmiascore16 import bootstrap, development, panels, rate, read

T = np.r_[np.arange(45) % 3 == 2, True]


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
        for key in ("deadline", "direct", "linked", "kills", "winner", "hazard"):
            i, p = read(z, s, key, path if key in ("deadline", "winner", "hazard") else base)
            post = panels(z, i)
            b = post["kill"]
            j = i[b]
            with np.load(OUT / f"jasminevalue-{s}-local.npz") as f:
                u = z["idx"][j]
                slot = np.searchsorted(f["idx"], u)
                np.testing.assert_array_equal(f["idx"][slot], u)
                prob = f["finish"][slot]
            q = p["dist"][b]
            moves = dict(raw=q, common=reprice(q, prob))
            if key == "deadline":
                live = z["live"][j]
                w = live[:, 5:] / live[:, 5:].sum(1, keepdims=True)
                neutral = moves["common"].copy()
                mass = neutral[:, :45].reshape(-1, 5, 9)
                r = np.arange(len(b))[:, None]
                alt = mass[r, rotate(live)[:, 5:] - 5] * live[:, 5:, None]
                moves["rotate"] = np.c_[alt.reshape(-1, 45), neutral[:, 45]]
                even = w[:, :, None] * mass.sum(1, keepdims=True)
                moves["equal"] = np.c_[even.reshape(-1, 45), neutral[:, 45]]
            for policy, m in moves.items():
                p0 = m[:, :45].reshape(-1, 5, 3, 3)
                np.testing.assert_allclose(m.sum(1), 1, atol=1.0e-8)
                assert not p0[~z["live"][j, 5:]].any()
                model = dict(dist=m, p=p0, win=p["win"][b], act=p["act"][b], derived=m[:, T].sum(1))
                pool[key + "_" + policy] = rate(z, j, model)
        tests = [
            ("deadline_common", k)
            for k in (
                "deadline_raw",
                "direct_common",
                "linked_common",
                "winner_common",
                "hazard_common",
                "deadline_rotate",
                "deadline_equal",
            )
        ]
        tests.extend([("linked_common", "kills_common"), ("direct_common", "direct_raw")])
        for label in ("kill", "first", "multiple", "late"):
            group = np.flatnonzero(np.isin(b, post[label]))
            stat = bootstrap(d, z["r"][j[group]])
            for model, ref in tests:
                for task in ("full", "person", "time", "hold", "any", "abort"):
                    if label != "kill" and task not in ("full", "person"):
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
    table.to_csv(OUT / "kalmiamix.csv", index=False, float_format="%.10f")
    print(table.query('split=="strict" and scope=="kill" and task=="full"').to_string(index=False))


if __name__ == "__main__":
    main()
