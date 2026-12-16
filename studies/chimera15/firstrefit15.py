"""Separate finer event timing from the effect of including round endings in training."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from firstcomplete15 import tick_labels
from firstfactor15 import fields_for
from firstout15 import labels
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    old, _ = labels(h, prev)
    t, end = tick_labels(h)
    linked = old.sum(1) > 0
    known = t.sum(1) > 0
    event = known & (t[:, 10] == 0)
    side = t[:, :5].sum(1)
    fields = fields_for(d, h, r, groups)
    rows = []
    for suffix in ("", "maps"):
        for task, valid, y in [("event", known, event.astype(float)), ("which_side", event, side)]:
            existing = np.load(DEST / f"firstfactor{suffix}-local-{task}.npz")
            out = {"sampled": existing["route"]}
            for key in ("linked", "full", "direct", "interactions"):
                out[key] = np.full(n, np.nan)
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    test = te[same[te]] if name else te
                    for key, field in [
                        ("linked", "route"),
                        ("full", "route"),
                        ("direct", "direct"),
                        ("interactions", "linked"),
                    ]:
                        train = tr[valid[tr] & ~same[tr]]
                        if key == "linked":
                            train = train[linked[train]]
                        wt = round_weights(d.iloc[train])
                        z = fields[field]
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
            assert all(np.isfinite(v).all() for v in out.values())
            np.savez(DEST / f"firstrefit{suffix}-local-{task}.npz", **out)
            for group, mask in dict(all=known, quiet=groups["quiet"], linked=linked, ending=end <= 640).items():
                ix = valid[:n] & mask[:n]
                frame = dev[ix]
                w = weights(frame)
                truth = y[:n][ix]
                loss = {k: (v[ix] - truth) ** 2 for k, v in out.items()}
                for ctrl, key in [
                    ("sampled", "linked"),
                    ("linked", "full"),
                    ("sampled", "full"),
                    ("direct", "full"),
                    ("full", "interactions"),
                ]:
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
            pd.DataFrame(rows).to_csv(DEST / "firstrefit.csv", index=False)


if __name__ == "__main__":
    main()
