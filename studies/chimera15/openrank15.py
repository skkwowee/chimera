"""Test whether the most displaced player's path explains the opening effect."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from stackmark15 import inputs
from swing15 import DEST, weights


def rank_paths(d, h, repeats=0):
    pos = h[:, ::4, :, :3].reshape(-1, 5, 2, 5, 3).astype(float) / 1000
    active = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    full = active.all((1, 2))
    rounds = d["round"].to_numpy()
    time = d.seconds.to_numpy()
    count = np.zeros(len(h), int)
    result = {
        k: np.zeros((len(h), 4)) for k in ("all", "drop_far", "drop_near", "drop_random", "far", "near", "dynamic")
    }
    generators = {f"draw{i}": np.random.default_rng(7500 + i) for i in range(repeats)}
    result.update({k: np.zeros((len(h), 4)) for k in generators})
    rng = np.random.default_rng(1515)
    for indices in d.groupby(["series", "demo", (d["round"] - 1) // 12]).indices.values():
        if rounds[indices[0]] > 24:
            continue
        prior = []
        for k in sorted(set(rounds[indices])):
            rows = indices[rounds[indices] == k]
            if prior:
                assert (rounds[prior] < k).all()
                keep = active[prior, :, None, :]
                for i in rows[full[rows]]:
                    count[i] = len(prior)
                    diff = pos[i, None, :, :, :, None, :] - pos[prior, :, :, None, :, :]
                    costs = np.linalg.norm(diff, axis=-1)
                    cost = costs.mean(1)
                    rank = (cost * keep).max(3).mean(0).argsort(1)
                    far = rank[:, -1]
                    near = rank[:, 0]
                    slot = np.arange(5)[None, :]
                    for key, mask in (
                        ("all", np.ones((2, 5), bool)),
                        ("drop_far", slot != far[:, None]),
                        ("drop_near", slot != near[:, None]),
                        ("drop_random", slot != rng.integers(5, size=(2, 1))),
                        ("far", slot == far[:, None]),
                        ("near", slot == near[:, None]),
                        *((name, slot != g.integers(5, size=(2, 1))) for name, g in generators.items()),
                    ):
                        use = keep & mask[None, :, :, None]
                        result[key][i] = (
                            np.stack([(cost * use).sum((2, 3)) / use.sum((2, 3)), (cost * use).max((2, 3))], -1)
                            .mean(0)
                            .ravel()
                        )
                    per_frame = (costs * keep[:, None]).max((3, 4)).mean((0, 1))
                    result["dynamic"][i] = result["all"][i]
                    result["dynamic"][i, 1::2] = per_frame
            prior.append(rows[np.argmin(time[rows])])
    return count, result


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, z = rank_paths(d, h)
    usable = count > 0
    blocks = {**z, "t_only": z["all"][:, :2], "ct_only": z["all"][:, 2:]}
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    truth = np.eye(5)[y[:n]]
    t = np.where(y < 3, y != 1, -1)
    w = weights(dev)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    rows = []
    baseline = pd.read_csv(DEST / "openshrink.csv")
    for split in ("teams", "maps"):
        scores = predict(d, state, {k: np.tile(v, 12) for k, v in blocks.items()}, usable, t, n, split)
        scores["scaled"] = predict(d, state, {"all": z["all"]}, usable, t, n, split, strength=0.25 * np.sqrt(12))["all"]
        for block, q in ref.items():
            losses = {key: ((update(q, delta, "change") - truth) ** 2).sum(1) for key, delta in scores.items()}
            new = losses["all"]
            prev = baseline.query("recipe=='copies12' and split==@split and block==@block")
            np.testing.assert_allclose(w @ new, prev.brier.item(), atol=1e-7, rtol=0)
            for key, old in losses.items():
                if key == "all":
                    continue
                diff = old - new
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        control=key,
                        reference=w @ old,
                        brier=w @ new,
                        quiet=w @ (quiet * diff),
                        maps=(by > 0).sum(),
                        **interval(dev, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openrank.csv", index=False)


if __name__ == "__main__":
    main()
