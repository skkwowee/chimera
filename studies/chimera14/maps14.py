"""Matched ablation of global coordinates on maps excluded from development training."""

import numpy as np
import pandas as pd
import torch
from activity14 import activity_inputs
from features14 import OUT, ROOT, development
from joint14 import SEEDS, fit, split, training_targets
from relative14 import localize
from search14 import scoring


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, h, r, y = development()
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    targets = training_targets(d, y, a, device)
    c, x, alive = activity_inputs(d, h, r, device)
    rc, rx = localize(c, x)
    # Only the final embedding is used. Both retain earlier activity summaries.
    features = {"global": (c, x[:, -1:].clone(), alive), "relative": (rc, rx[:, -1:].clone(), alive)}
    del x, rx, h, r
    dest = OUT / "excluded_map"
    dest.mkdir(exist_ok=True)
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    pred = {k: np.full((len(SEEDS), len(idx), 5), np.nan) for k in features}
    for fold in range(8):
        train, test = split(d, fold)
        for name in sorted(d.iloc[test]["map"].unique()):
            tr = train[d.iloc[train]["map"].values != name]
            te = test[d.iloc[test]["map"].values == name]
            assert set(d.iloc[tr]["map"]).isdisjoint(d.iloc[te]["map"]) and len(tr) > 0
            for i, seed in enumerate(SEEDS):
                for key, inputs in features.items():
                    path = dest / f"{fold}-{name}-{seed}-{key}.npz"
                    if not path.exists():
                        p = fit(
                            "joint",
                            seed,
                            torch.tensor(tr, device=device),
                            torch.tensor(te, device=device),
                            inputs,
                            targets,
                            stages=(2, 3, 5, 8, 12),
                            exponent=1.0,
                            frames=1,
                        )[-1, :, 1:]
                        np.savez(path.with_suffix(".tmp.npz"), p=p, idx=te, tr=tr)
                        path.with_suffix(".tmp.npz").replace(path)
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["tr"], tr)
                        np.testing.assert_array_equal(z["idx"], te)
                        pred[key][i, te] = z["p"]
            print(fold, name, len(tr), len(te), flush=True)
    rows = []
    for name in ["all", *sorted(d.iloc[idx]["map"].unique())]:
        take = idx if name == "all" else idx[d.iloc[idx]["map"].values == name]
        scores = {k: scoring(d, y, take, p.mean(0)[take]) for k, p in pred.items()}
        gain = scores["global"] - scores["relative"]
        rows.append(
            dict(
                map=name,
                windows=len(take),
                series=len(gain),
                absolute_brier=scores["global"].mean(),
                relative_brier=scores["relative"].mean(),
                gain=gain.mean(),
                improved=int((gain > 0).sum()),
            )
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "excluded_map.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
