"""Average over possible action counts after a postplant update.
The conditional model sees realized outcomes only in training. Test five
distinct intermediate targets against direct win forecasts using the
same team inputs. Integrate each separately. A count distribution assumes
conditional independence among players. No actual future state is fed to
a held prediction. Development only.
"""

import numpy as np
import pandas as pd
from fusebehavior16 import TASKS, features, labels
from fuserisk16 import counts, sets
from fusevalue16 import value
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary


def predict_inputs():
    r, tick, age, live, _, base = features()
    with np.load(OUT / "fusepulse-local.npz") as z:
        x, marker = z["x"], z["bomb"]
    i = np.arange(len(r))[:, None]
    motion = x[:, -1, :, :3] - x[:, 1, :, :3]

    def estimate(v):
        near = np.exp(-np.linalg.norm(x[:, -1, :, :3] + 2 * v - marker[:, None], axis=2) / 900)
        reach = (near * live).reshape(-1, 2, 5)
        return np.c_[reach.sum(2), reach.max(2), np.where(live.reshape(-1, 2, 5), reach, 1).min(2)]

    base["projection"] = np.c_[base["direct"], estimate(motion)]
    base["rotated"] = np.c_[base["direct"], estimate(motion[i, rotate(live)])]
    base["reverse"] = np.c_[base["direct"], estimate(-motion)]
    return r, tick, age, live, base


def scenarios(live):
    number = live.reshape(-1, 2, 5).sum(2)
    count = np.indices((6, 6)).reshape(2, 36).T
    changed = np.minimum(number[:, None], count)
    left = number[:, None] - changed
    attrition = np.concatenate([left, (left == 0), np.diff(left, axis=2)], axis=2)
    action = np.concatenate([changed, (changed > 0), np.diff(changed, axis=2)], axis=2)
    return attrition, action


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, live, base = predict_inputs()
    future = labels(r, tick)
    y = 1 - d.win.to_numpy()[r]
    attrition, action = scenarios(live)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        with np.load(OUT / f"fusebehavior-{split}-local.npz") as z:
            np.testing.assert_array_equal((idx, tick[use]), (z["r"], z["tick"]))
            p = {k: z[k] for k in ("place", "motion", "sight", "full", "other")}
        groups = list(sets(d, n, r, split))
        full = {k: np.full(len(r), np.nan) for k in base}
        for a, b in groups:
            for key, x in base.items():
                full[key][b] = binary(x, y, a, b)
        pred = {k: v[use] for k, v in full.items()}
        for h, task in enumerate(TASKS):
            pair = future[..., h].reshape(-1, 2, 5).sum(2)
            actual = pair[:, 0] * 6 + pair[:, 1]
            grid = attrition if h == 0 else action
            for name in ("direct", "strength", "projection") if h == 0 else ("direct",):
                panel = np.full((len(r), 36), np.nan)
                for a, b in groups:
                    panel[b] = value(base[name], grid, y, actual, a, b)
                for kind, q in p.items():
                    pooled = (counts(q[:, :, h]) * panel[use]).sum(1)
                    pred[f"{name}_{task}_{kind}"] = pooled
        pred["blend"] = (pred["direct_death_full"] + pred["strength_death_full"]) / 2
        pred["simple"] = (pred["direct"] + pred["strength"]) / 2
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez_compressed(OUT / f"fuseflow-{split}-local.npz", r=idx, tick=tick[use], **pred)
        for scope, mask in dict(
            all=age[use] >= 0, early=age[use] <= 5, middle=(age[use] >= 10) & (age[use] <= 15), late=age[use] >= 20
        ).items():
            diff = setup(d, idx[mask])
            truth = y[use][mask]
            loss = {k: (v[mask] - truth) ** 2 for k, v in pred.items()}
            for k, v in pred.items():
                if scope != "all" and k not in (
                    "direct",
                    "place",
                    "projection",
                    "blend",
                    "direct_death_full",
                    "direct_close_full",
                    "direct_leave_full",
                    "strength",
                ):
                    continue
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=len(truth),
                    rounds=len(np.unique(idx[mask])),
                    rate=truth.mean(),
                    forecast=v[mask].mean(),
                    brier=loss[k].mean(),
                )
                for ref in (
                    "strength",
                    "place",
                    "move",
                    "direct",
                    "simple",
                    "projection",
                    "direct_death_motion",
                    "direct_death_full",
                ):
                    row.update({ref + "_" + key: val for key, val in diff(loss[ref] - loss[k]).items()})
                rows.append(row)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseflow.csv", index=False)
    print(
        out.query("scope=='all' and model in ('strength','direct','direct_death_full','blend')")[
            [
                "split",
                "model",
                "n",
                "rate",
                "brier",
                "strength_gain",
                "place_gain",
                "direct_gain",
                "direct_low",
                "direct_high",
                "simple_gain",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
