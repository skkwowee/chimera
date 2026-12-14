"""Development stress test. Drop all training series involving either held team name."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from features14 import HERE, OUT, ROOT, development
from refit14 import predict
from report14 import report
from search14 import TASKS, split


def teams(frame):
    return set(frame.pair.str.split("|", regex=False).explode())


def partition(d, fold):
    tr, te = split(d, fold)
    blocked = teams(d.iloc[te])
    assert all(blocked)
    keep = d.iloc[tr].pair.map(lambda p: blocked.isdisjoint(p.split("|")))
    tr = tr[keep.to_numpy()]
    assert len(tr) > 0 and teams(d.iloc[tr]).isdisjoint(blocked)
    assert set(d.iloc[tr].series).isdisjoint(d.iloc[te].series)
    return tr, te


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=6)
    stage = parser.parse_args().round
    dest = OUT / f"unseen{stage}"
    dest.mkdir(exist_ok=True)
    source = (HERE / f"development/pool{stage}.json").read_bytes()
    key = hashlib.sha256(source).hexdigest()
    specs = json.loads(source)
    d, h, r, y = development()
    actions = np.concatenate([np.load(folder / "behavior.npy") for folder in (ROOT, ROOT / "extra")])
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    pred = {
        label: {task: np.full((len(idx), 5 if task == "endpoint" else 2), np.nan) for task in TASKS}
        for label in ["control", "candidate"]
    }
    support = []
    for fold in range(8):
        tr, te = partition(d, fold)
        support.append(
            dict(
                fold=fold,
                training_windows=len(tr),
                training_series=d.iloc[tr].series.nunique(),
                training_maps=d.iloc[tr].groupby(["series", "demo"]).ngroups,
                held_windows=len(te),
            )
        )
        print(support[-1], flush=True)
        path = dest / f"fold{fold}.npz"
        if not path.exists():
            ix = np.concatenate([tr, te])
            base, candidate = predict(
                d.iloc[ix].drop(columns="win").reset_index(drop=True),
                h[ix],
                r[ix],
                np.arange(len(tr)),
                np.arange(len(tr), len(ix)),
                d.win.values[tr],
                y[tr],
                actions[tr],
                specs,
            )
            arrays = {
                f"{label}_{task}": p
                for label, group in [("control", base), ("candidate", candidate)]
                for task, p in group.items()
            }
            np.savez(path.with_suffix(".tmp.npz"), tr=tr, te=te, key=key, **arrays)
            path.with_suffix(".tmp.npz").replace(path)
        with np.load(path) as z:
            assert z["key"].item() == key
            np.testing.assert_array_equal(z["tr"], tr)
            np.testing.assert_array_equal(z["te"], te)
            for label, group in pred.items():
                for task, p in group.items():
                    p[te] = z[f"{label}_{task}"]
    results = report(d.iloc[idx], y[idx], **pred)
    pd.DataFrame(support).to_csv(dest / "support.csv", index=False)
    summary = results["summary"].drop(columns=["recommend"])
    summary.to_csv(dest / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
