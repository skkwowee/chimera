"""Check paired differences by map, degree of detour and seed."""

import json

import numpy as np
import pandas as pd
from run import OUT, ROOT, SEEDS
from score import summarize


def detours(h, route):
    live = h[:, -1, :, 5] > 0
    xyz = h[:, -1, :, :3]
    euclid = np.linalg.norm(xyz[:, :5, None] - xyz[:, None, 5:], axis=-1)
    actual = np.where(live[:, :5, None] & live[:, None, 5:], euclid, np.inf).min((1, 2)).clip(max=4500)
    mesh = np.where(live, route[:, -1, :, 2] * 1500, np.inf).min(1)
    assert (mesh >= actual - 0.002).all()
    return mesh - actual


def main():
    d = pd.read_csv(ROOT / "rows.csv")
    base = pd.read_csv(ROOT / "expanded/predictions.csv")
    h = np.load(ROOT / "history.npy", mmap_mode="r")
    gap = detours(h, np.load(OUT / "routes.npy", mmap_mode="r")[: len(d)])
    with np.load(OUT / "held.npz") as z, np.load(ROOT / "endpoint/held.npz") as b:
        d["win_gain"] = (base.relational - d.win) ** 2 - (z["win"] - d.win) ** 2
        y = np.eye(5)[b["y"]]
        d["endpoint_gain"] = ((b["p"][:, 2] - y) ** 2 - (z["endpoint"] - y) ** 2).sum(1)
    metrics = json.loads((OUT / "metrics.json").read_text())
    result = []

    def record(label, rows):
        s = summarize(rows, ["win_gain", "endpoint_gain"])
        result.append(dict(subset=label, series=len(s), windows=len(rows), **s.mean().to_dict()))

    record("all", d)
    for task in ["win", "endpoint"]:
        np.testing.assert_allclose(
            result[0][task + "_gain"], metrics[task]["effects"]["straight"]["gain"], rtol=0, atol=1e-12
        )
    record("gap_under_500", d[gap < 500])
    record("gap_at_least_500", d[gap >= 500])
    for name, rows in d.groupby("map"):
        record("map_" + name, rows)
    for seed in SEEDS:
        rows = d.copy()
        for fold in range(8):
            ix = d.index[d.fold == fold]
            for task, folder, key, idx in [("win", "expanded", "win", "index"), ("endpoint", "endpoint", "p", "idx")]:
                with (
                    np.load(ROOT / folder / f"relational-{seed}-{fold}.npz") as ref,
                    np.load(OUT / f"{task}-{seed}-{fold}.npz") as test,
                ):
                    np.testing.assert_array_equal(ref[idx], ix)
                    np.testing.assert_array_equal(test["index"], ix)
                    target = d.win.values[ix] if task == "win" else y[ix]
                    gain = (ref[key] - target) ** 2 - (test[key] - target) ** 2
                    rows.loc[ix, task + "_gain"] = gain if task == "win" else gain.sum(1)
        record("seed_" + str(seed), rows)
    table = pd.DataFrame(result)
    print(table.to_string(index=False))
    table.to_csv(OUT / "diagnostics.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
