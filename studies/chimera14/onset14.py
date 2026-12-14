"""Separate new posture changes from persistence using cached development forecasts."""

import json

import numpy as np
import pandas as pd
from behavior14 import ACTIONS, VARIANTS
from features14 import HERE, OUT, ROOT
from joint14 import SEEDS, split
from player_pool14 import score


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    frame = d.iloc[idx]
    h = np.load(ROOT / "history.npy", mmap_mode="r")
    y = np.load(ROOT / "behavior.npy")
    specs = json.loads((HERE / "development/pool6.json").read_text())
    rows = []
    for action, channel, threshold in [("walk", 10, 0), ("crouch", 11, 0.5)]:
        j = ACTIONS.index(action)
        truth = y[:, :, j]
        active = h[:, -1, :, channel] > threshold
        preds = {k: np.full(truth.shape, np.nan) for k in [*VARIANTS, *specs]}
        for fold in range(8):
            _, te = split(d, fold)
            with np.load(OUT / "behavior" / f"{fold}-{action}.npz") as z:
                np.testing.assert_array_equal(z["idx"], te)
                for i, key in enumerate(VARIANTS):
                    preds[key][te] = z["p"][:, :, i]
            for task, spec in specs.items():
                (name,) = spec["neural"]
                kind = name.split("-")[0]
                seeds = []
                for seed in SEEDS:
                    with np.load(OUT / "audit_actions" / f"{kind}-{seed}-{fold}.npz") as z:
                        np.testing.assert_array_equal(z["idx"], te)
                        seeds.append(z["behavior"][:, :, j])
                preds[task][te] = np.mean(seeds, axis=0)
        assert all(np.isfinite(p).all() for p in preds.values())
        for group, include in [("all", np.ones_like(active)), ("onset", ~active)]:
            lab = np.where(include, truth, -1)
            scores = {k: score(frame, lab, p) for k, p in preds.items()}
            for k, s in scores.items():
                rows.append(
                    dict(
                        action=action,
                        group=group,
                        model=k,
                        observations=int((lab >= 0).sum()),
                        positives=int((lab == 1).sum()),
                        brier=s.brier.mean(),
                        concordance=s.con.mean(),
                        above_half=int((s.con > 0.5).sum()),
                        better_than_snapshot=int((s.brier < scores["snapshot"].brier).sum()),
                    )
                )
    table = pd.DataFrame(rows)
    ref = pd.read_csv(HERE / "development/within_team6.csv").set_index(["task", "action"])
    for row in table.itertuples():
        if row.group == "all" and row.model in specs:
            np.testing.assert_allclose(row.concordance, ref.loc[(row.model, row.action), "concordance"], atol=1e-8)
    table.to_csv(OUT / "onset.csv", index=False)
    print(table[table.model.isin(["snapshot", "group", "endpoint"])].to_string(index=False))


if __name__ == "__main__":
    main()
