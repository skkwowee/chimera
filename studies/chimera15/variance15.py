"""Separate changes in average single-model Brier from gains due to seed averaging."""

import numpy as np
import pandas as pd
from normalize15 import MODES
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts, weights


def audit(shared=False):
    from search14 import target

    d, y, models = load_forecasts()
    rows = []
    tasks = ["direction", "win"] if shared else ["change", "direction", "win"]
    for task in tasks:
        if task == "change":
            t = np.where(y < 3, (y != 1).astype(int), -1)
            original = "rep-17-1-1"
            variants = {m: f"norm-17-1-1-{m}" for m in MODES}
            p = models["candidate"]["endpoint"].astype(float)
            base = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
            share = 0.5
            ref = pd.read_csv(DEST / "norm.csv").set_index("recipe")
        else:
            t = target(d, y, task)
            original = f"diff{task}-17-teams" if shared else f"{task}-17-ordinary"
            prefix = "scaled" if shared else "norm"
            variants = {m: f"{prefix}{task}-17-{m}" for m in MODES}
            base = models["candidate"][task][:, 1].astype(float)
            share = 0.25
            ref = pd.read_csv(DEST / f"{prefix}sides.csv").set_index(["recipe", "epoch", "share"])
        ref = ref.sort_index()
        sel = t >= 0
        w = weights(d[sel])
        for mode, key in {"raw": original, **variants}.items():
            forecasts = np.load(DEST / f"{key}.npy")
            assert forecasts.shape == (3, len(EPOCHS), len(d)) and np.isfinite(forecasts).all()
            for epoch, pred in zip(EPOCHS, forecasts[:, :, sel].transpose(1, 0, 2), strict=True):
                mean = pred.mean(0)
                single = w @ ((pred - t[sel]) ** 2).mean(0)
                ensemble = w @ (mean - t[sel]) ** 2
                variance = w @ pred.var(0)
                np.testing.assert_allclose(single - ensemble, variance, atol=1e-12)
                blend = w @ (share * mean + (1 - share) * base[sel] - t[sel]) ** 2
                if mode != "raw":
                    index = f"{key}-{epoch}-0.5" if task == "change" else (key, epoch, share)
                    np.testing.assert_allclose(blend, ref.loc[index, "brier"])
                rows.append(
                    dict(
                        task=task,
                        scale=mode,
                        epoch=epoch,
                        single=single,
                        ensemble=ensemble,
                        variance=variance,
                        mean_sd=w @ pred.std(0),
                        blend=blend,
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(DEST / ("shared_variance.csv" if shared else "variance.csv"), index=False)
    print(result.query("epoch==12").round(6).to_string(index=False))


if __name__ == "__main__":
    audit()
