"""Compare equally sized history ensembles across two development protocols."""

from itertools import combinations

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from integrate15 import offset
from sequence15 import EPOCHS
from swing15 import DEST, weights


def load(valid):
    def get(name):
        return np.load(DEST / f"{name}.npy")

    prefixes = {"shortxyz": "mapshort", "xyz": "mapcontext", "short": "transfer", "full": "transfer"}
    maps = {k: np.concatenate([get(f"{v}-{k}"), get(f"maprepeat-{k}")])[:, valid] for k, v in prefixes.items()}
    teams = {}
    for frames, ordinary, masked in [(1, "short", "shortxyz"), (17, "full", "xyz")]:
        teams[ordinary] = np.concatenate([get(f"{s}-{frames}-1-1") for s in ("seq", "rep")])[:, EPOCHS.index(12), valid]
        teams[masked] = get(f"local-{frames}-1-1-xyz")[:, EPOCHS.index(12), valid]
    for a in [*teams.values(), *maps.values()]:
        assert a.shape == (6, valid.sum()) and np.all((a >= 0) & (a <= 1))
    return maps, teams


def main():
    d, y, base, valid = data()
    maps, teams = load(valid)
    expected = pd.read_csv(DEST / "mapshort.csv").set_index("recipe")
    first = {key: maps[key][:3].mean(0) for key in expected.index}
    check = evaluate(d, y, first["full"], first).set_index("recipe")
    np.testing.assert_allclose(check[expected.columns], expected, atol=1e-12)
    w = weights(d)
    rows = []
    pairs = []
    for protocol, models in [("map_team", maps), ("team", teams), ("team_blend", teams)]:
        avg = {key: a.mean(0) for key, a in models.items()}
        if protocol == "team_blend":
            avg = {key: offset((p + base) / 2, 0.1) for key, p in avg.items()}
        for key in ("full", "shortxyz"):
            pairs.append(evaluate(d, y, avg[key], avg).assign(protocol=protocol, control=key))
        for left, right in [("shortxyz", "xyz"), ("short", "full")]:
            mixed = np.stack(
                [
                    np.where(np.isin(np.arange(6), idx)[:, None], models[left], models[right]).mean(0)
                    for idx in combinations(range(6), 3)
                ]
            )
            if protocol == "team_blend":
                mixed = offset((mixed + base) / 2, 0.1)
            for name, mask in [
                ("all", np.ones(len(y), bool)),
                ("excluding_nuke", d["map"].ne("nuke").to_numpy()),
                ("nuke", d["map"].eq("nuke").to_numpy()),
            ]:
                wt = w[mask] / w[mask].sum()
                losses = (mixed[:, mask] - y[mask]) ** 2 @ wt
                for key, p in avg.items():
                    loss = wt @ (p[mask] - y[mask]) ** 2
                    rows.append(
                        dict(
                            protocol=protocol,
                            subset=name,
                            mix=left + "_" + right,
                            control=key,
                            brier=loss,
                            mixed_mean=losses.mean(),
                            mixed_min=losses.min(),
                            mixed_max=losses.max(),
                            improved=(losses < loss).sum(),
                        )
                    )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(
        table.query("protocol=='team_blend' and control=='full' and subset=='all'").brier, 0.13238428381699055
    )
    table.to_csv(DEST / "masked_equal.csv", index=False)
    paired = pd.concat(pairs, ignore_index=True)
    paired.to_csv(DEST / "masked_paired.csv", index=False)
    print(table.query("mix=='shortxyz_xyz' and subset=='all'").round(6).to_string(index=False))
    print(paired.query("control=='full' and recipe=='shortxyz'")[["protocol", "gain", "lower", "upper", "improved"]])


if __name__ == "__main__":
    main()
