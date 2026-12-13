"""Recover auxiliary behavior predictions from exact development refits of round-six selections."""

import json

import numpy as np
import pandas as pd
import torch
from activity14 import STAGES, activity_inputs
from behavior14 import ACTIONS
from features14 import HERE, OUT, ROOT, development
from joint14 import SEEDS, fit, split, training_targets
from refit14 import recipe


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, h, r, y = development()
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    feat = activity_inputs(d, h, r, device)
    targets = training_targets(d, y, a, device)
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    dest = OUT / "audit_actions"
    dest.mkdir(exist_ok=True)
    specs = json.loads((HERE / "development/pool6.json").read_text())
    results = []
    for task, spec in specs.items():
        (name,) = spec["neural"]
        builder, config, stages = recipe(name)
        assert builder is activity_inputs and stages == STAGES[: len(stages)]
        kind = name.split("-")[0]
        folder = "condition" if kind == "poolShort" else "activity"
        pred = np.full((len(SEEDS), len(idx), 10, 5), np.nan, dtype=np.float32)
        for i, seed in enumerate(SEEDS):
            for fold in range(8):
                filename = f"{kind}-{seed}-{fold}.npz"
                path = dest / filename
                tr, te = [torch.tensor(v, device=device) for v in split(d, fold)]
                if not path.exists():
                    aux = []
                    p = fit(
                        seed=seed,
                        tr=tr,
                        te=te,
                        features=feat,
                        targets=targets,
                        stages=stages,
                        action_output=aux,
                        **config,
                    )
                    np.savez(path.with_suffix(".tmp.npz"), idx=te.cpu().numpy(), p=p, behavior=np.concatenate(aux))
                    path.with_suffix(".tmp.npz").replace(path)
                with np.load(path) as z, np.load(OUT / folder / filename) as original:
                    np.testing.assert_array_equal(z["idx"], te.cpu().numpy())
                    np.testing.assert_array_equal(original["idx"], z["idx"])
                    np.testing.assert_allclose(z["p"], original["p"][: len(stages)], atol=1e-5)
                    pred[i, z["idx"]] = z["behavior"]
                print(task, seed, fold, flush=True)
        assert np.isfinite(pred).all()
        for j, action in enumerate(ACTIONS):
            valid = a[idx, :, j] >= 0
            count = valid.sum(1)
            frame = d.iloc[idx].copy()
            loss = (pred[:, :, :, j].mean(0) - a[idx, :, j]) ** 2
            frame["loss"] = (valid * loss).sum(1) / count.clip(min=1)
            series = frame[count > 0].groupby(["series", "demo", "round"]).loss.mean().groupby(level=0).mean()
            results.append(
                dict(task=task, name=name, action=action, observations=int(valid.sum()), brier=series.mean())
            )
        pd.DataFrame(results).to_csv(OUT / "audit_actions.csv", index=False)


if __name__ == "__main__":
    main()
