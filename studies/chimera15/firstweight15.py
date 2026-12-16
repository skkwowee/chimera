"""Check whether weighting differences explain miscalibration in quiet scenes."""

import sys

import numpy as np
import pandas as pd
from firstfactor15 import fields_for
from firstout15 import labels
from revision15 import windows
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def interval(frame, w, delta):
    by = pd.DataFrame({"mass": w, "value": w * delta}).groupby(frame.series.to_numpy()).sum()
    assert len(by) == 16
    draws = np.random.default_rng(1515).integers(0, len(by), (20000, len(by)))
    sample = by.value.to_numpy()[draws].sum(1) / by.mass.to_numpy()[draws].sum(1)
    low, high = np.quantile(sample, [0.025, 0.975])
    return dict(gain=w @ delta, lower=low, upper=high, improved=(by.value > 0).sum())


def main(winner=False, rescore=False):
    from features14 import development

    d, h, r, _ = development()
    dev, _, models = load_forecasts()
    n = len(dev)
    prev, groups = windows(d, h)
    quiet = groups["quiet"]
    t, _ = labels(h, prev)
    known = t.sum(1) > 0
    event = known & (t[:, 10] == 0)
    x = None if rescore else fields_for(d, h, r, groups)["route"]
    rows = []
    for suffix in ("", "maps"):
        tasks = (
            [("win", np.ones(len(d), bool), d.win.to_numpy())]
            if winner
            else [("event", known, event.astype(float)), ("which_side", event, t[:, :5].sum(1))]
        )
        for task, valid, y in tasks:
            original = (
                np.full(n, np.nan) if winner else np.load(DEST / f"firstfactor{suffix}-local-{task}.npz")["route"]
            )
            out = {k: np.full(n, np.nan) for k in ("round", "slice", "only", "prior", "window")}
            adjustment = np.full(n, np.nan)
            for f in range(0 if rescore else 8):
                tr, te = partition(d, f)
                for name in [None] if not suffix else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[valid[tr] & ~same[tr]]
                    test = te[same[te]] if name else te
                    q = quiet[train]
                    wt = round_weights(d.iloc[train])
                    sub = weights(d.iloc[train[q]])
                    adjust = logit(sub @ y[train[q]]) - logit(np.average(y[train[q]], weights=wt[q]))
                    adjustment[test] = adjust
                    strat = wt.copy()
                    for keep in (q, ~q):
                        strat[keep] = weights(d.iloc[train[keep]]) * wt[keep].sum()
                    for key, ix, w in (
                        ("round", train, wt),
                        ("slice", train, strat),
                        ("only", train[q], sub),
                        ("window", train, np.ones(len(train))),
                    ):
                        model = HistGradientBoostingRegressor(
                            max_iter=55,
                            max_leaf_nodes=7,
                            min_samples_leaf=80,
                            early_stopping=False,
                            l2_regularization=6,
                            random_state=15,
                        )
                        model.fit(x[ix], y[ix], sample_weight=w / w.mean())
                        out[key][test] = model.predict(x[test]).clip(0.005, 0.995)
                print(suffix or "teams", task, f, flush=True)
            if rescore:
                out = dict(np.load(DEST / f"firstweight{suffix}-local-{task}.npz"))
            if winner:
                original = out["round"]
            np.testing.assert_allclose(original, out["round"], atol=1e-9)
            if not rescore:
                out["prior"] = expit(logit(original) + adjustment)
                if winner:
                    out["candidate"] = models["candidate"]["win"][:, 1].astype(float)
                    out["candidate_prior"] = expit(logit(out["candidate"]) + adjustment)
            assert all(np.isfinite(v).all() for v in out.values())
            if not rescore:
                np.savez(DEST / f"firstweight{suffix}-local-{task}.npz", **out)
            mask = valid[:n] & quiet[:n]
            frame = dev[mask]
            truth = y[:n][mask]
            for scheme, w in [("balanced", weights(frame)), ("window", np.full(len(frame), 1 / len(frame)))]:
                for key, v in out.items():
                    if key == "round":
                        continue
                    if key == "candidate":
                        continue
                    baseline = out["candidate"] if key == "candidate_prior" else original
                    old = (baseline[mask] - truth) ** 2
                    new = (v[mask] - truth) ** 2
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            task=task,
                            scheme=scheme,
                            recipe=key,
                            windows=len(frame),
                            observed=w @ truth,
                            original=w @ baseline[mask],
                            predicted=w @ v[mask],
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
            pd.DataFrame(rows).to_csv(DEST / ("firstweightwin.csv" if winner else "firstweight.csv"), index=False)


if __name__ == "__main__":
    main("--winner" in sys.argv, "--rescore" in sys.argv)
