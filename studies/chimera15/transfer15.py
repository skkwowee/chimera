"""Hold out the evaluated map in addition to the existing team exclusions."""

import numpy as np
import torch
from compare15 import evaluate
from sequence15 import Change, train
from swing15 import DEST, partition, round_weights

SETTINGS = {"full": (17, True), "short": (1, True), "independent": (17, False)}
SEEDS = (315, 415, 515)


def partitions(d, y):
    covered = []
    for fold in range(8):
        tr, te = partition(d, fold)
        for mapname in sorted(set(d.iloc[te]["map"])):
            take = d["map"].eq(mapname).to_numpy()
            a = tr[(y[tr] < 3) & ~take[tr]]
            b = te[take[te]]
            assert len(a) > 0 and len(b) > 0 and mapname not in set(d.iloc[a]["map"])
            covered.extend(b)
            yield fold, mapname, a, b
    np.testing.assert_array_equal(sorted(covered), np.flatnonzero(d.fold >= 0))


def main(settings=SETTINGS, prefix="transfer", transform=None, factories=None, seeds=SEEDS):
    from coordinate14 import no_map
    from features14 import development

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    valid = idx[y[idx] < 3]
    inputs = no_map(d, h, r, "cuda")
    target = torch.tensor(y != 1, dtype=torch.float32, device="cuda")
    w = torch.tensor(round_weights(d), dtype=torch.float32, device="cuda")
    splits = list(partitions(d, y))
    forecasts = {}
    for name, (frames, attention) in settings.items():
        current = inputs if transform is None else transform(inputs, name)
        pred = np.full((len(seeds), len(idx)), np.nan)
        for fold, mapname, tr, te in splits:
            for i, seed in enumerate(seeds):
                pred[i, te] = train(
                    current,
                    target,
                    w,
                    tr,
                    te,
                    frames,
                    attention,
                    seed,
                    factory=Change if factories is None else factories[name],
                    checkpoints=(12,),
                )[0]
            print(name, fold, mapname, len(tr), len(te), flush=True)
        assert np.isfinite(pred).all()
        np.save(DEST / f"{prefix}-{name}.npy", pred)
        forecasts[name] = pred.mean(0)[valid]
    if "full" not in forecasts:
        forecasts["full"] = np.load(DEST / "transfer-full.npy").mean(0)[valid]
    result = evaluate(d.iloc[valid], (y[valid] != 1).astype(int), forecasts["full"], forecasts)
    result.to_csv(DEST / f"{prefix}.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
