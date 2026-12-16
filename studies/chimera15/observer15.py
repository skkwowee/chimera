"""Screen synchronized replay flags for changes in team advantage and round result."""

import numpy as np
import pandas as pd
from checkhundred15 import blend
from checksubstitute15 import interval
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights

NAMES = ("spotted", "flash", "scope", "objective")


def features(a, h, r):
    on = a > 0
    a = a.copy()
    a[..., 1] = a[..., 1].clip(0, 5) / 5

    def total(v):
        return v.reshape(len(a), 2, 5, -1).sum(2).reshape(len(a), -1)

    latest = total(a[:, -1])
    recent = total(a[:, -5:].mean(1))
    distant = total(a[:, :-5].mean(1))
    moves = np.linalg.norm(h[:, -1, :, :3] - h[:, -5, :, :3], axis=2) / 500
    shift = r[:, -1, :, 2] - r[:, -5, :, 2]
    turn = np.abs((h[:, -1, :, 3] - h[:, -5, :, 3] + 180) % 360 - 180) / 180
    action = np.stack([moves, shift, turn], 2) * (h[:, -1, :, 5:6] > 0)
    activity = on[:, -9:-4].any(1)

    def response(flags):
        return total(flags[:, :, :, None] * action[:, :, None, :])

    peer = np.roll(activity.reshape(len(a), 2, 5, 4), 1, 2).reshape(activity.shape)
    history = np.column_stack([latest, recent, distant, total(on.any(1))])
    return {
        "basic": np.zeros((len(a), 0)),
        "now": latest,
        "past": history,
        "response": np.column_stack([history, response(activity)]),
        "peer": np.column_stack([history, response(peer)]),
        **{k: latest[:, [j, j + 4]] for j, k in enumerate(NAMES)},
    }


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(labels, y[:n])
    a = np.load(DEST / "observed_local.npy")
    assert a.shape == (*h.shape[:3], 4) and not a[h[:, :, :, 5] <= 0].any()
    audit = []
    for j, key in enumerate(NAMES):
        v = a[:n, :, :, j] > 0
        audit.append(
            dict(
                channel=key,
                now=v[:, -1].any(1).sum(),
                history=v.any((1, 2)).sum(),
                demos=dev.loc[v.any((1, 2)), "demo"].nunique(),
                retained=v[:, 1:][v[:, :-1]].mean(),
            )
        )
    pd.DataFrame(audit).to_csv(DEST / "observer_audit.csv", index=False)
    view = features(a, h, r)
    blocks = make_blocks(d, h, r)
    base = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy", "motion")])
    fixed = np.load(DEST / "clockgate-teams-exact-mass.npy")
    refwin = m["candidate"]["win"][:, 1]
    folds = [partition(d, i) for i in range(8)]
    live = h[:n, :, :, 5] > 0
    stable = (live == live[:, [-1]]).all((1, 2))
    w = weights(dev)
    rows = []
    for task, t in [
        ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
        ("change", np.where(y < 3, y != 1, -1)),
        ("win", d.win.to_numpy()),
    ]:
        pred = {}
        for name, extra in view.items():
            x = np.column_stack([base, extra])
            p = np.full((n, 2), np.nan)
            for tr, te in folds:
                train = tr[t[tr] >= 0]
                wt = round_weights(d.iloc[train])
                z = ((x - x[train].mean(0)) / x[train].std(0).clip(min=1e-4)).clip(-6, 6)
                clf = LogisticRegression(C=0.005, max_iter=400).fit(z[train], t[train], sample_weight=wt / wt.mean())
                p[te] = clf.predict_proba(z[te])
            assert np.isfinite(p).all()
            pred[name] = p
        for group, mask in [("all", np.ones(n, bool)), ("stable", stable), ("spotted", a[:n, -1, :, 0].any(1))]:
            if task == "win":
                scores = {"reference": (refwin - dev.win.to_numpy()) ** 2}
            else:
                scores = {"reference": ((fixed - np.eye(5)[labels]) ** 2).sum(1)}
            for name, p in pred.items():
                if task == "win":
                    value = (0.75 * refwin + 0.25 * p[:, 1] - dev.win.to_numpy()) ** 2
                else:
                    value = ((blend(fixed, p, task) - np.eye(5)[labels]) ** 2).sum(1)
                scores[name] = np.where(mask, value, scores["reference"])
            for ctrl, key in [(k, name) for k in ("reference", "basic") for name in view if name != k] + [
                ("peer", "response"),
                ("now", "past"),
            ]:
                delta = scores[ctrl] - scores[key]
                rows.append(
                    dict(
                        task=task,
                        group=group,
                        windows=mask.sum(),
                        control=ctrl,
                        recipe=key,
                        reference=w @ scores[ctrl],
                        overall=w @ scores[key],
                        **interval(dev, w, delta),
                    )
                )
        print(task, flush=True)
    table = pd.DataFrame(rows)
    print(
        table.query("control=='reference'")
        .sort_values("gain", ascending=False)
        .head(10)
        .round(7)
        .to_string(index=False)
    )
    table.to_csv(DEST / "observer.csv", index=False)


if __name__ == "__main__":
    main()
