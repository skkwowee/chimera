"""Validate player heads from all neural components of pass 12 on development folds."""

import json

import numpy as np
import pandas as pd
import torch
from behavior14 import ACTIONS, VARIANTS
from blend14 import read
from features14 import HERE, OUT, ROOT, development
from joint14 import SEEDS, fit, split, training_targets
from refit14 import recipe
from within_team14 import concordance


def recover(name, d, idx, features, targets, device):
    _, config, stages = recipe(name)
    folder = OUT / "player_pool" / name
    folder.mkdir(parents=True, exist_ok=True)
    result = np.full((len(SEEDS), len(idx), 10, 5), np.nan, np.float32)
    team = np.full((len(SEEDS), len(idx), 6), np.nan, np.float32)
    for i, seed in enumerate(SEEDS):
        for fold in range(8):
            tr, te = split(d, fold)
            path = folder / f"{seed}-{fold}.npz"
            if not path.exists():
                aux = []
                p = fit(
                    seed=seed,
                    tr=torch.tensor(tr, device=device),
                    te=torch.tensor(te, device=device),
                    features=features,
                    targets=targets,
                    stages=stages,
                    action_output=aux,
                    **config,
                )
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, idx=te, p=p[-1], behavior=np.concatenate(aux))
                tmp.replace(path)
            with np.load(path) as z:
                np.testing.assert_array_equal(te, z["idx"])
                team[i, te] = z["p"]
                result[i, te] = z["behavior"]
            print(name, seed, fold, flush=True)
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    expected = np.column_stack([read(d, idx, name, "win")[:, 1], read(d, idx, name, "endpoint")])
    np.testing.assert_allclose(team.mean(0), expected, atol=1e-5)
    return result.mean(0)


def score(frame, y, p):
    eligible = y >= 0
    count, con = concordance(p, y)
    brier = ((p - y) ** 2 * eligible).sum(1) / eligible.sum(1).clip(min=1)
    scores = frame.assign(brier=np.where(eligible.any(1), brier, np.nan), con=np.where(count > 0, con, np.nan))
    series = scores.groupby(["series", "demo", "round"])[["brier", "con"]].mean().groupby(level=0).mean()
    assert len(series) == 16 and series.notna().all().all()
    return series


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, h, r, y = development()
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    targets = training_targets(d, y, a, device)
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    specs = json.loads((HERE / "development/pool12.json").read_text())
    names = sorted({name for spec in specs.values() for name in spec["neural"]})
    heads = {}
    for builder in dict.fromkeys(recipe(name)[0] for name in names):
        features = builder(d, h, r, device)
        for name in names:
            if recipe(name)[0] is builder:
                heads[name] = recover(name, d, idx, features, targets, device)
        del features
    for task, spec in specs.items():
        heads[task] = np.mean([heads[name] for name in spec["neural"]], axis=0)
    rows = []
    for j, action in enumerate(ACTIONS):
        labels = a[idx, :, j]
        probes = np.full((*labels.shape, len(VARIANTS)), np.nan)
        for fold in range(8):
            _, te = split(d, fold)
            with np.load(OUT / "behavior" / f"{fold}-{action}.npz") as z:
                np.testing.assert_array_equal(te, z["idx"])
                probes[te] = z["p"]
        assert np.isfinite(probes).all()
        for subset, mask in {"all": np.ones(len(idx), bool), "full": (h[idx, -1, :, 5] > 0).all(1)}.items():
            frame = d.iloc[idx[mask]]
            predictions = {k: probes[mask, :, i] for i, k in enumerate(VARIANTS)}
            predictions.update({k: v[mask, :, j] for k, v in heads.items()})
            scores = {k: score(frame, labels[mask], p) for k, p in predictions.items()}
            for k, s in scores.items():
                rows.append(
                    dict(
                        action=action,
                        subset=subset,
                        model=k,
                        observations=int((labels[mask] >= 0).sum()),
                        brier=s.brier.mean(),
                        concordance=s.con.mean(),
                        above_half=int((s.con > 0.5).sum()),
                        better_than_group=int((s.brier < scores["group"].brier).sum()),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "player_pool12.csv", index=False)


if __name__ == "__main__":
    main()
