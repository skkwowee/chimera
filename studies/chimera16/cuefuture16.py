"""After measuring a turn, predict a subsequent directed hit and the responder's round win."""

import sys

import numpy as np
import pandas as pd
from cuecheck16 import look, observations
from history16 import DEST, OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    hits = np.zeros((len(d), 17, 10, 10), bool)
    hits[:, 1:] = np.load(DEST / "contact_local.npy", mmap_mode="r") > 0
    spot = "--spot" in sys.argv
    cut = "--cut" in sys.argv
    sender = "--sender" in sys.argv
    links = np.load(OUT / "spots-local.npy", mmap_mode="r") if spot else hits
    records = observations(h, links)
    # t+1 completes the response. Bins t+2 and t+3 give a full second of later damage.
    when = (records.t == 15) if cut else (records.t <= 13)
    z = records[(records.role == (0 if sender else 1)) & when].reset_index(drop=True)
    i, t, j, b, k, a = [z[key].to_numpy() for key in ["i", "t", "responder", "opponent", "other", "ally"]]
    start = h[i, t]
    end = h[i, t + 1]
    rows = np.arange(len(i))
    side = j // 5
    hp = end[..., 5].reshape(-1, 2, 5)
    pos = start[rows, j, :3]
    prior = look(start[rows, j])
    move = end[rows, j, :3] - pos
    gaze = look(end[rows, j])

    def measure(slot):
        delta = start[rows, slot, :3] - pos
        dist = np.linalg.norm(delta, axis=1)
        axis = delta / dist.clip(min=1)[:, None]
        state = np.stack(
            [
                np.log1p(dist),
                np.sum(axis * prior, 1),
                np.sum(axis * look(h[i, t - 1, j]), 1),
                end[rows, slot, 5],
                end[rows, slot, 7],
            ],
            1,
        )
        after = (gaze * axis).sum(1)
        dynamic = np.stack([after, after > 0.95, after > 0.995, (axis * move).sum(1)], 1)
        return state, dynamic

    real, x = measure(b)
    alt, control = measure(k)
    if cut:
        # This label covers all replay cuts regardless of subsequent observation availability.
        delay = np.load(OUT / "outcomes-local.npz")["damage"][i, j, b]
        hit = (delay > 0) & (delay <= 64)
    else:
        hit = hits[i, t + 2, j, b] | hits[i, t + 3, j, b]
    win = d.win.to_numpy()[i] != side
    base = np.column_stack(
        [
            side,
            d.seconds.to_numpy()[i] + (t - 15) * 0.5,
            end[rows, j, 5],
            end[rows, j, 7],
            end[rows, a, 5],
            np.linalg.norm(start[rows, a, :3] - pos, axis=1),
            (hp > 0).sum(2),
            hp.sum(2),
            end[:, 0, 13],
            np.linalg.norm(move, axis=1),
            (gaze * prior).sum(1),
            hits[i, t + 1, j, b],
            hits[i, t + 1, b, j],
            real,
            alt,
        ]
    )
    designs = dict(context=base, actual=np.column_stack([base, x]), matched=np.column_stack([base, control]))
    test = np.flatnonzero(i < len(dev))
    frame = dev.iloc[i[test]].reset_index(drop=True)
    # Nested weighting gives equal mass per forecast within a round, then per eligible response.
    _, inverse, count = np.unique(i[test], return_inverse=True, return_counts=True)
    w = weights(dev.iloc[np.unique(i[test])])[inverse] / count[inverse]
    assert np.isclose(w.sum(), 1)
    out = []
    for split in ("teams", "maps"):
        for task, target in [("hit", hit), ("win", win)]:
            predictions = {key: np.full(len(i), np.nan) for key in designs}
            for _, _, tr, te in folds(d, split == "maps"):
                fit = np.isin(i, tr)
                evaluate = np.isin(i, te)
                if not evaluate.any():
                    continue
                for key, features in designs.items():
                    scale = StandardScaler().fit(features[fit])
                    model = LogisticRegression(C=0.05, max_iter=300).fit(scale.transform(features[fit]), target[fit])
                    predictions[key][evaluate] = model.predict_proba(scale.transform(features[evaluate]))[:, 1]
            y = target[test].astype(float)
            p = predictions["actual"][test]
            assert np.isfinite(p).all()
            new = (p - y) ** 2
            for key in ("context", "matched"):
                old = (predictions[key][test] - y) ** 2
                out.append(
                    dict(
                        split=split,
                        task=task,
                        control=key,
                        responses=len(y),
                        windows=len(count),
                        positives=int(y.sum()),
                        observed=w @ y,
                        predicted=w @ p,
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(out)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-10)
    name = ("spot" if spot else "cue") + ("sender" if sender else "") + ("cut" if cut else "future")
    table.to_csv(OUT / (name + ".csv"), index=False)
    print(table.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
