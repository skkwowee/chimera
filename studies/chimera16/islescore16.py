"""Score the held directed models and legality of predicted replies.

Time collapses the four triggerjoint bins at exactly tick 64. A
seven-state response combines trades with all opposing second kills
to match replymix. Ties use the outside class as in islegrid. Include
a comparison without tied first kills. Named events have one outside
class each. Equal pause weights, series intervals with fixed predictions.
Development only.
"""

import numpy as np
import pandas as pd
from edgejoint16 import reduce
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from islenet16 import KEYS, path
from islevalue16 import aggregate, closed, constrain
from tidetail16 import intervals


def total(q):
    q = q.reshape(len(q), -1)
    return np.c_[q, 1 - q.sum(1)]


def collapse(j):
    v = aggregate(j).reshape(len(j), 2, 2, 4).sum(1)
    return total(np.c_[v[:, :, 0], v[:, :, 1], v[:, :, 2:].sum(2)])


def main():
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        z = {k: f[k] for k in ["pos", "delay", "reply", "valid", "r", "near", "tied", "tick"]}
        masks = {s: f[s + "_test"].any(0) for s in SPLITS}
    last = closed(z)
    for split, use in masks.items():
        r = z["r"][use]
        n = len(r)

        def get(key, item, r=r, split=split):
            with np.load(OUT / f"{key}-{split}-local.npz") as f:
                np.testing.assert_array_equal(r, f["r"])
                return f[item].astype(float)

        pair = z["pos"][use]
        target = np.zeros((n, 2, 50))
        k = np.flatnonzero(pair[:, 0] < 50)
        target[k, (z["delay"][use][k, 0] >= 64).astype(int), pair[k, 0]] = 1
        j = target[:, :, :, None] * np.eye(4)[z["reply"][use]][:, None, None, :]
        np.testing.assert_array_equal(j, constrain(j, last[use]))
        y = dict(
            edge=total(target.sum(1)),
            time=total(target),
            hit=np.eye(51)[pair[:, 1]],
            sequence=collapse(j),
            detail=total(aggregate(j)),
            trade=j[:, :, :, 2].sum((1, 2))[:, None],
        )
        trig = get("triggerjoint", "time").reshape(n, 2, 2, 50).sum(2)
        law = get("focalprice", "pressure")
        prev = get("replymix", "full")
        old = total(np.c_[prev[:, 1:3], prev[:, 3:5] + prev[:, 5:7], prev[:, 7:9] + prev[:, 9:11]])
        pred = dict(
            edge=dict(support=law, timed=total(trig.sum(1))),
            time=dict(timed=total(trig)),
            hit=dict(direct=get("edgevalue", "full")),
            sequence=dict(replymix=old),
            detail={},
            trade={},
        )
        for key in KEYS:
            with np.load(path(split, key)) as f:
                np.testing.assert_array_equal(f["r"], r)
                np.testing.assert_array_equal(f["tick"], z["tick"][use])
                raw = f["detail"].astype(float)
                joint = constrain(raw, last[use])
                if key == "linked":
                    pred["sequence"]["unmasked"] = collapse(raw)
                    pred["detail"]["unmasked"] = total(aggregate(raw))
                    pred["trade"]["unmasked"] = raw[:, :, :, 2].sum((1, 2))[:, None]
                pred["sequence"][key] = collapse(joint)
                pred["detail"][key] = total(aggregate(joint))
                pred["trade"][key] = joint[:, :, :, 2].sum((1, 2))[:, None]
                for t in [40, 100, 200] if key == "linked" else [200]:
                    q = f[f"q{t}"].astype(float)
                    name = key if t == 200 else str(t)
                    pred["edge"][name] = total(q[:, 0].sum(1))
                    pred["time"][name] = total(q[:, 0])
                    pred["hit"][name] = total(q[:, 1].sum(1))
        for what in ["shooter", "victim", "side", "pair"]:
            y[what] = reduce(y["edge"], what)
            pred[what] = {key: reduce(p, what) for key, p in pred["edge"].items()}
        for task, bank in pred.items():
            truth = y[task]
            loss = {k: ((p - truth) ** 2).sum(1) for k, p in bank.items()}
            for p in bank.values():
                assert p.min() >= -1e-6
                if task != "trade":
                    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            scopes = {"all": r >= 0}
            if split == "strict" and task in ["edge", "time", "sequence", "trade"]:
                scopes.update(near=z["near"][use], untied=~z["tied"][use])
            keys = [k for k in bank if k != "linked"]
            for scope, m in scopes.items():
                frame = d.iloc[r[m]]
                w = np.full(len(frame), 1 / len(frame))
                diff = np.stack([loss[k][m] - loss["linked"][m] for k in keys], 1)
                ci = intervals(frame, w, diff)
                for i, k in enumerate(keys):
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            ref=k,
                            n=m.sum(),
                            base=w @ loss[k][m],
                            brier=w @ loss["linked"][m],
                            gain=w @ diff[:, i],
                            **{name: val[i] for name, val in ci.items()},
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "islescore.csv", index=False, float_format="%.10f")
    print(
        table.query("split=='strict' and scope=='all' and task in ('time','sequence','edge','hit')")
        .iloc[:, :12]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
