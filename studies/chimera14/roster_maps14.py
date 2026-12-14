"""Test whether player availability helps generalize to an excluded development map."""

import argparse

import numpy as np
import pandas as pd
import torch
from blend14 import project
from coordinate14 import no_map
from features14 import OUT, ROOT, development
from joint14 import SEEDS, fit, split, training_targets
from pairnet14 import pair_inputs
from refit14 import recipe
from roster14 import labels
from search14 import scoring, target
from unseen14 import partition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-teams", action="store_true")
    exclude = parser.parse_args().exclude_teams
    run = "roster_maps_teams" if exclude else "roster_maps"
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, h, r, y = development()
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    targets = training_targets(d, y, a, device)
    features = pair_inputs(d, h, r, device)
    ordinary = no_map(d, h, r, device)
    dest = OUT / run
    dest.mkdir(exist_ok=True)
    kinds = ["rosterSeparate", "rosterBoth", "noMapStrong"]
    pred = {k: np.full((len(SEEDS), len(idx), 6), np.nan, dtype=np.float32) for k in kinds}
    for fold in range(8):
        train, test = partition(d, fold) if exclude else split(d, fold)
        for name in sorted(d.iloc[test]["map"].unique()):
            tr = train[d.iloc[train]["map"].values != name]
            te = test[d.iloc[test]["map"].values == name]
            assert len(tr) and name not in set(d.iloc[tr]["map"])
            extra = torch.tensor(labels(d, h, tr), device=device, dtype=torch.float32)
            assert (extra[te] == -1).all()
            for i, seed in enumerate(SEEDS):
                for key in kinds:
                    _, config, stages = recipe(f"{key}-e8-n3")
                    path = dest / f"{fold}-{name}-{seed}-{key}.npz"
                    if not path.exists():
                        p = fit(
                            seed=seed,
                            tr=torch.tensor(tr, device=device),
                            te=torch.tensor(te, device=device),
                            features=ordinary if key == "noMapStrong" else features,
                            targets=targets,
                            stages=stages,
                            horizon_labels=extra,
                            **config,
                        )[-1]
                        assert np.isfinite(p).all()
                        tmp = path.with_suffix(".tmp.npz")
                        np.savez(tmp, p=p, idx=te, tr=tr)
                        tmp.replace(path)
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["tr"], tr)
                        np.testing.assert_array_equal(z["idx"], te)
                        pred[key][i, te] = z["p"]
                print(fold, name, seed, len(tr), len(te), flush=True)
    assert all(np.isfinite(v).all() for v in pred.values())
    rows = []
    for task in ["direction", "endpoint"]:
        truth = target(d, y, task)
        for name in ["all", *sorted(d.iloc[idx]["map"].unique())]:
            take = idx if name == "all" else idx[d.iloc[idx]["map"].values == name]
            take = take[truth[take] >= 0]
            scores = {k: scoring(d, truth, take, project(v.mean(0), task)[take].astype(float)) for k, v in pred.items()}
            for control in ["rosterSeparate", "noMapStrong"]:
                diff = scores[control] - scores["rosterBoth"]
                assert diff.notna().all() and len(diff)
                rows.append(
                    dict(
                        task=task,
                        map=name,
                        control=control,
                        windows=len(take),
                        series=len(diff),
                        baseline=scores[control].mean(),
                        linked=scores["rosterBoth"].mean(),
                        gain=diff.mean(),
                        improved=int((diff > 0).sum()),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{run}.csv", index=False)
    print(table[table["map"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
