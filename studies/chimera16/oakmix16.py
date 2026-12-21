"""Reconcile the site race with remaining utility and opening timing.

Trial weights fixed after screening the simpler blends on development.
Mix the six-state distributions at one half. For 'split' use one half
for resolution and one quarter for the overall winner, restoring the
odds ratio of the two unresolved branches from the averaged distribution.
'Pool' averages the round and inverse-square-root networks first.
All comparisons are on frozen development predictions only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN, joint
from oaknet16 import SPLITS, path, read
from order16 import weights
from tidetail16 import intervals


def reconcile(p, q):
    mix = (p + q) * 0.5
    flow = mix @ LINK
    v = mix[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
    return joint(flow, v, (0.75 * p + 0.25 * q) @ WIN)


def main():
    d = development()[0]
    z = read()
    rows = []
    for split in SPLITS:
        mask = z[split + "_test"].any(0)
        r = z["r"][mask]
        x = {}
        for key in ("joint", "round", "pure"):
            with np.load(path(split, key)) as f:
                np.testing.assert_array_equal(r, f["r"])
                if key != "pure":
                    x[key] = f["chain"].astype(float).sum(1)
                x["direct_" + key] = f["direct"].astype(float)
        target = np.eye(6)[z["target"][mask]]
        frame = d.iloc[r].reset_index(drop=True)
        unique = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        np.testing.assert_array_equal(frame.win.to_numpy(), target @ WIN)
        for policy, key in [("clock", "joint"), ("review", "round")]:
            with np.load(OUT / f"oakearly-{split}-{policy}-local.npz") as f:
                np.testing.assert_array_equal(r, f["r"])
                bank = {k: f[k] for k in ("marsh", "both", "north", "blend")}
            p = bank["both"]
            q = x[key]
            both = (x["round"] + x["joint"]) / 2
            bank.update(
                half=0.5 * (p + q),
                split=reconcile(p, q),
                pure=reconcile(p, x["direct_pure"]),
                direct=reconcile(p, x["direct_" + key]),
                pool=reconcile(p, both),
                pooled_direct=reconcile(p, (x["direct_round"] + x["direct_joint"]) / 2),
                no_stock=reconcile(bank["north"], both),
                no_north=reconcile(bank["blend"], both),
            )
            for v in bank.values():
                np.testing.assert_allclose(v.sum(1), 1.0, atol=1e-6)
                assert v.min() >= -1.0e-8
                assert v[z["left"][mask] <= 15, :2].max() <= 1.0e-8
            np.savez(OUT / f"oakmix-{split}-{policy}-local.npz", r=r, **bank)
            for scope, keep in [("all", r >= 0), ("first", unique), ("early", frame.seconds.to_numpy() <= 30)]:
                w = weights(frame[keep]) if policy == "review" else np.ones(keep.sum()) / keep.sum()
                pairs = [
                    ("marsh", "pool"),
                    ("both", "pool"),
                    ("no_stock", "pool"),
                    ("pooled_direct", "pool"),
                    ("no_north", "pool"),
                ]
                if scope == "all":
                    pairs += [
                        ("marsh", "half"),
                        ("marsh", "split"),
                        ("pure", "split"),
                        ("direct", "split"),
                        ("split", "pool"),
                    ]
                for task, proj in [
                    ("win", WIN[:, None]),
                    ("joint", np.eye(6)),
                    ("resolution", LINK),
                    ("plant", LINK[:, 1:2]),
                ]:
                    scores = {k: np.square((v[keep] - target[keep]) @ proj).sum(1) for k, v in bank.items()}
                    delta = np.stack([scores[a] - scores[b] for a, b in pairs], 1)
                    ci = intervals(frame[keep], w, delta)
                    for j, (a, b) in enumerate(pairs):
                        rows.append(
                            dict(
                                split=split,
                                policy=policy,
                                scope=scope,
                                task=task,
                                ref=a,
                                model=b,
                                n=keep.sum(),
                                base=w @ scores[a],
                                score=w @ scores[b],
                                gain=w @ delta[:, j],
                                **{k: v[j] for k, v in ci.items()},
                            )
                        )
            if split == "strict" and policy == "clock":
                for i in (16064, 17838):
                    k = np.flatnonzero(r == i).item()
                    print(
                        i,
                        target[k],
                        [
                            (a, round((bank[a][k] @ LINK)[1], 4), round(bank[a][k] @ WIN, 4))
                            for a in ("marsh", "both", "pool")
                        ],
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "oakmix.csv", index=False, float_format="%.10f")
    print(
        table.query("scope=='all' and task in ['resolution','win'] and ref=='marsh' and model=='pool'")
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
