"""Development probes for five-second behavior, scored on observably labeled players only."""

import os
import time

import numpy as np
import pandas as pd
import torch
from activity14 import activity_inputs
from features14 import OUT, ROOT, development
from search14 import split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACTIONS = ["move", "turn", "area", "crouch", "walk"]
VARIANTS = ["prior", "snapshot", "activity", "group"]


def designs(c, x):
    # Base current side, pose and economy plus game state. Exclude history and velocity.
    state = np.broadcast_to(c[:, None, :], (*x.shape[:2], c.shape[-1]))
    snapshot = np.concatenate([state[:, :, :28], x[:, :, :15]], axis=-1)
    # Exclude the two changes in nearest route distance at each scale from own history.
    own = x[:, :, 54:].reshape(len(c), 10, 2, 11)[:, :, :, :9].reshape(len(c), 10, 18)
    activity = np.concatenate([snapshot, x[:, :, 15:19], own], axis=-1)
    group = np.concatenate([activity, state[:, :, 28:], x[:, :, 19:54], x[:, :, [63, 64, 74, 75]]], axis=-1)
    return dict(snapshot=snapshot, activity=activity, group=group)


def summarize(d, idx, labels, pred):
    results = []
    for j, action in enumerate(ACTIONS):
        known = labels[idx, :, j] >= 0
        count = known.sum(1)
        frame = d.iloc[idx].copy()
        for k, name in enumerate(VARIANTS):
            squared = (pred[:, :, j, k] - labels[idx, :, j]) ** 2
            frame[name] = np.where(known, squared, 0).sum(1) / count.clip(min=1)
        rounds = frame[count > 0].groupby(["series", "demo", "round"])[VARIANTS].mean()
        series = rounds.groupby(level=0).mean()
        assert len(series) == 16
        results.append(
            dict(
                action=action,
                players=int(known.sum()),
                windows=int((count > 0).sum()),
                rounds=len(rounds),
                series=len(series),
                **series.mean().to_dict(),
                activity_better=int((series.activity < series.snapshot).sum()),
                group_better=int((series.group < series.activity).sum()),
            )
        )
    return pd.DataFrame(results)


def main():
    torch.set_num_threads(3)
    d, h, r, _ = development()
    labels = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    c, x, live = activity_inputs(d, h, r, "cpu")
    assert not ((labels >= 0).any(2) & ~live.numpy()).any()
    features = designs(c.numpy(), x[:, -1].numpy())
    del c, x, h, r
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    pred = np.full((len(idx), 10, 5, 4), np.nan)
    dest = OUT / "behavior"
    dest.mkdir(exist_ok=True)
    for fold in range(8):
        tr, te = split(d, fold)
        for j, action in enumerate(ACTIONS):
            file = dest / f"{fold}-{action}.npz"
            if not file.exists():
                valid = labels[tr, :, j] >= 0
                target = labels[tr, :, j][valid]
                estimates = [np.full((len(te), 10), target.mean())]
                for key in VARIANTS[1:]:
                    if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                        raise SystemExit("cutoff")
                    feat = features[key]
                    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.1))
                    model.fit(feat[tr][valid], target)
                    p = model.predict_proba(feat[te].reshape(-1, feat.shape[-1]))[:, 1].reshape(len(te), 10)
                    estimates.append(p)
                np.savez(file.with_suffix(".tmp.npz"), idx=te, p=np.stack(estimates, axis=-1))
                file.with_suffix(".tmp.npz").replace(file)
            with np.load(file) as z:
                np.testing.assert_array_equal(z["idx"], te)
                pred[te, :, j] = z["p"]
            print(fold, action, flush=True)
    assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
    summary = summarize(d, idx, labels, pred)
    summary.to_csv(OUT / "behavior.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
