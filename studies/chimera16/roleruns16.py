"""Test temporal ordering of proximity changes at fixed role dwell times."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights
from orderparts16 import main
from readyorder16 import builder as readiness


def swap(seq, rng):
    edges = np.r_[0, np.flatnonzero(np.diff(seq)) + 1, len(seq)]
    ids = seq[edges[:-1]]
    length = np.diff(edges)
    if len(ids) < 4:
        return seq
    interior = np.arange(1, len(ids) - 1)
    for _ in range(12):
        ix = np.r_[0, rng.permutation(interior), len(ids) - 1]
        actors = ids[ix]
        if (np.diff(actors) == 0).any():
            continue
        candidate = np.repeat(actors, length[ix])
        if not np.array_equal(candidate, seq):
            return candidate
    return seq


def histories(h):
    stable = ((h[:, :, :, 5] > 0) == (h[:, -1:, :, 5] > 0)).all((1, 2))
    live = h[:, -1, :, 5] > 0
    stable &= live.reshape(-1, 2, 5).any(2).all(1)
    pos = h[..., :3]
    dist = np.linalg.norm(pos[:, :, :5, None] - pos[:, :, None, 5:], axis=-1)
    dist = np.where(live[:, None, :5, None] & live[:, None, None, 5:], dist, np.inf)
    pair = dist.reshape(len(h), 17, 25).argmin(2)
    runs = np.stack([pair // 5, pair % 5], 1)
    alt = runs.copy()
    rng = np.random.default_rng(1617)
    for r in np.flatnonzero(stable):
        for side in (0, 1):
            alt[r, side] = swap(runs[r, side], rng)
    np.testing.assert_array_equal(np.sort(alt, axis=2), np.sort(runs, axis=2))
    for t in (0, -1):
        np.testing.assert_array_equal(runs[:, :, t], alt[:, :, t])
    np.testing.assert_array_equal((np.diff(runs, axis=2) != 0).sum(2), (np.diff(alt, axis=2) != 0).sum(2))
    return stable, runs, alt


def builder(h, state, full):
    base = readiness(h, state, full)["counts"]
    stable, roles, alt = histories(h)
    changed = (roles != alt).any((1, 2))
    np.save(OUT / "roleruns-mask-local.npy", changed)
    repeat = roles == roles[:, :, -1:]
    switches = np.diff(roles, axis=2) != 0
    common = np.column_stack(
        [
            base,
            stable,
            stable[:, None] * repeat.mean(2),
            stable[:, None] * switches.mean(2),
            stable[:, None] * np.logical_and.accumulate(repeat[:, :, ::-1], axis=2).mean(2),
        ]
    )

    def temporal(seq):
        turn = np.diff(seq, axis=2) != 0
        back = (seq[:, :, 2:] == seq[:, :, :-2]) & turn[:, :, 1:]
        recent = (seq[:, :, 8:] == seq[:, :, -1:]).mean(2)
        z = np.column_stack([turn[:, :, -6:].mean(2), back.sum(2) / 4, recent, (turn[:, 0] & turn[:, 1]).mean(1)])
        return np.column_stack([common, z * stable[:, None]])

    return dict(stability=np.column_stack([base, stable]), common=common, actual=temporal(roles), swapped=temporal(alt))


def evaluate():
    dev, _, _ = load_forecasts()
    target = np.eye(8)[sequence()[: len(dev)]]
    mask = np.load(OUT / "roleruns-mask-local.npy")[: len(dev)]
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        data = dict(np.load(OUT / f"roleruns-{split}-local.npz"))
        data["counts"] = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        pred = {k: np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1) for k, q in data.items()}
        for sample, use in (("all", np.ones(len(dev), bool)), ("changed", mask)):
            frame = dev[use]
            w = weights(frame)
            for key, ref in (
                ("actual", "counts"),
                ("actual", "common"),
                ("actual", "swapped"),
                ("common", "stability"),
                ("stability", "counts"),
            ):
                for task in ("winner", "sequence"):
                    if task == "winner":
                        a, b = [(pred[k][use] - frame.win.to_numpy()) ** 2 for k in (ref, key)]
                    else:
                        a, b = [((data[k][use] - target[use]) ** 2).sum(1) for k in (ref, key)]
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            task=task,
                            control=ref,
                            recipe=key,
                            windows=len(frame),
                            reference=w @ a,
                            brier=w @ b,
                            ece=score(pred[key][use], frame.win.to_numpy(), w)["ece"] if task == "winner" else None,
                            **interval(frame, w, a - b),
                        )
                    )
    t = pd.DataFrame(rows)
    print(t[t.split == "maps"].to_string(index=False))
    t.to_csv(OUT / "roleruns.csv", index=False)


if __name__ == "__main__":
    main(builder, "roleruns")
    evaluate()
