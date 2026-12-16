"""Marginalize conditional round values over forecast roster-change and ending outcomes."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from firstcomplete15 import tick_labels
from firstfactor15 import fields_for
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def model(x, y, w, classes):
    est = HistGradientBoostingClassifier(
        max_iter=65, max_leaf_nodes=9, min_samples_leaf=60, early_stopping=False, l2_regularization=4, random_state=15
    )
    est.fit(x, y, sample_weight=w / w.mean())
    np.testing.assert_array_equal(est.classes_, np.arange(classes))
    return est


def branches(x, y, w, tr, te, mass, shuffle=False):
    k = mass.shape[1]
    prob = mass[tr]
    if shuffle:
        prob = prob[np.random.default_rng(1516).permutation(len(tr))]
    i, label = np.nonzero(prob)
    wt = w[tr[i]] * prob[i, label]
    event = model(x[tr[i]], label, wt, k).predict_proba(x[te])
    eye = np.eye(k, dtype=np.float32)
    outcome = model(np.c_[x[tr[i]], eye[label]], y[tr[i]], wt, 2)
    # Evaluate every branch for every held row, without looking up held labels.
    values = np.stack([outcome.predict_proba(np.c_[x[te], np.broadcast_to(row, (len(te), k))])[:, 1] for row in eye], 1)
    np.testing.assert_allclose(event.sum(1), 1, atol=1e-7)
    return (event * values).sum(1), event


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, m = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    t, end = tick_labels(h)
    small = np.c_[t[:, :5].sum(1), t[:, 5:10].sum(1), t[:, 10]]
    terminal = (end <= 640)[:, None]
    full = np.c_[small * ~terminal, small * terminal]
    np.testing.assert_allclose(full.sum(1), 1, atol=1e-6)
    y = d.win.to_numpy()
    w = round_weights(d)
    fields = fields_for(d, h, r, groups)
    x = fields["route"].astype(np.float32)
    rows = []
    for suffix in ("", "maps"):
        pred = {k: np.full(n, np.nan) for k in ("direct", "three", "six", "shuffled", "straight")}
        q = np.full((n, 6), np.nan)
        for f in range(8):
            train, test = partition(d, f)
            for name in [None] if not suffix else sorted(d.iloc[test]["map"].unique()):
                same = d["map"].eq(name).to_numpy()
                tr = train[~same[train]]
                te = test[same[test]] if name else test
                assert np.isnan(q[te]).all()
                pred["direct"][te] = model(x[tr], y[tr], w[tr], 2).predict_proba(x[te])[:, 1]
                pred["three"][te], _ = branches(x, y, w, tr, te, small)
                pred["six"][te], q[te] = branches(x, y, w, tr, te, full)
                pred["shuffled"][te], _ = branches(x, y, w, tr, te, full, True)
                pred["straight"][te], _ = branches(fields["direct"].astype(np.float32), y, w, tr, te, full)
                print(suffix or "teams", f, name, flush=True)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
        np.savez(DEST / f"firstbranch{suffix}-local.npz", **pred, probs=q)
        if not suffix:
            pred["candidate"] = m["candidate"]["win"][:, 1].astype(float)
        for group, mask in dict(
            all=np.ones(n, bool), quiet=groups["quiet"][:n], stable=groups["stable"][:n], ending=terminal[:n, 0]
        ).items():
            frame = dev[mask]
            wt = weights(frame)
            loss = {k: (p[mask] - y[:n][mask]) ** 2 for k, p in pred.items()}
            for ctrl, old in loss.items():
                if ctrl == "six":
                    continue
                new = loss["six"]
                rows.append(
                    dict(
                        split=suffix or "teams",
                        group=group,
                        control=ctrl,
                        windows=len(frame),
                        reference=wt @ old,
                        brier=wt @ new,
                        **interval(frame, wt, old - new),
                    )
                )
        pd.DataFrame(rows).to_csv(DEST / "firstbranch.csv", index=False)


if __name__ == "__main__":
    main()
