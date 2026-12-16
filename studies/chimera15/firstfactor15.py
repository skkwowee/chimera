"""Factor the event and side probabilities from individual first-change identity."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from firstout15 import labels
from firsttrees15 import design
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def fields_for(d, h, r, groups):
    from features14 import make_blocks

    live = h[:, -1, :, 5] > 0
    i, a = np.nonzero(live)
    x, cuts = design(d, h, r, i, a)
    assert cuts["route"] == 29
    blocks = make_blocks(d, h, r)
    base = np.column_stack([blocks[k] for k in ("state", "phase", "economy", "motion")] + [groups["quiet"]])

    def agg(z):
        v = np.zeros((len(d), 10, z.shape[1]), np.float32)
        v[i, a] = z
        v = v.reshape(len(d), 2, 5, -1)
        mask = live.reshape(-1, 2, 5, 1)
        stats = [v.sum(2) / mask.sum(2), np.where(mask, v, np.inf).min(2), np.where(mask, v, -np.inf).max(2)]
        return np.column_stack([np.c_[u[:, 0], u[:, 1], u[:, 0] - u[:, 1]] for u in stats])

    direct = np.c_[base, agg(x[:, 13:21])]
    route = np.c_[direct, agg(x[:, 21:])]
    alignment = np.exp(-x[:, 25] / 650)
    peer = np.zeros(live.shape, dtype=float)
    peer[i, a] = alignment
    mask = live.reshape(-1, 5)
    order = np.argsort(~mask, axis=1, kind="stable")
    select = np.take_along_axis(order, mask.cumsum(1) % mask.sum(1, keepdims=True), axis=1)
    rotated = np.take_along_axis(peer.reshape(-1, 5), select, axis=1).reshape(-1, 10)[i, a]

    def linked(z):
        return np.c_[route, agg(z[:, None] * x[:, [2, 3, 7, 8, 9, 21, 22, 24]])]

    fields = dict(direct=direct, route=route, linked=linked(alignment), peer=linked(rotated))
    assert all(np.isfinite(z).all() for z in fields.values())
    return fields


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    t, _ = labels(h, prev)
    known = t.sum(1) > 0
    event = known & (t[:, 10] == 0)
    side = t[:, :5].sum(1)
    fields = fields_for(d, h, r, groups)
    rows = []
    for suffix in ("", "maps"):
        source = np.load(DEST / f"firstout{suffix}-local-routetree.npy")[:, :10]
        for task, valid, y in [("event", known, event.astype(float)), ("which_side", event, side)]:
            old = source.sum(1) if task == "event" else source[:, :5].sum(1) / source.sum(1)
            out = {k: np.full(n, np.nan) for k in fields}
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[valid[tr] & ~same[tr]]
                    test = te[same[te]] if name else te
                    wt = round_weights(d.iloc[train])
                    for key, z in fields.items():
                        model = HistGradientBoostingRegressor(
                            max_iter=55,
                            max_leaf_nodes=7,
                            min_samples_leaf=80,
                            early_stopping=False,
                            l2_regularization=6,
                            random_state=15,
                        )
                        model.fit(z[train], y[train], sample_weight=wt / wt.mean())
                        out[key][test] = model.predict(z[test]).clip(0.005, 0.995)
                print(suffix or "teams", task, f, flush=True)
            out["player"] = old
            assert all(np.isfinite(v).all() for v in out.values())
            np.savez(DEST / f"firstfactor{suffix}-local-{task}.npz", **out)
            for group, ix in (("all", valid[:n]), ("quiet", valid[:n] & groups["quiet"][:n])):
                frame = dev[ix]
                w = weights(frame)
                truth = y[:n][ix]
                loss = {k: (v[ix] - truth) ** 2 for k, v in out.items()}
                for ctrl, key in (("player", "route"), ("direct", "route"), ("route", "linked"), ("peer", "linked")):
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            task=task,
                            group=group,
                            control=ctrl,
                            recipe=key,
                            windows=len(frame),
                            observed=w @ truth,
                            predicted=w @ out[key][ix],
                            reference=w @ loss[ctrl],
                            brier=w @ loss[key],
                            **interval(frame, w, loss[ctrl] - loss[key]),
                        )
                    )
            pd.DataFrame(rows).to_csv(DEST / "firstfactor.csv", index=False)


if __name__ == "__main__":
    main()
