"""Stress-test two recent half-second summaries in an unchanged forecast stack."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import fit_offsets
from routecontrast15 import MODES, REPEAT, adjusted
from sixscene15 import update
from stackmark15 import apply, inputs
from swing15 import DEST, partition, weights


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    gate = np.load(DEST / "clockgate-teams-exact-mass.npy")
    base = construct(m["candidate"])["both"]
    live = h[:n, -1, :, 5] > 0
    stable = ((h[:n, :, :, 5] > 0) == live[:, None]).all((1, 2))
    w = weights(dev)
    truth = np.eye(5)[y[:n]]
    extra = views(np.load(DEST / "dense_local.npy", mmap_mode="r"))
    rows = []
    raw = extra["recent"].reshape(len(d), 2, 3)
    swapped = raw[:, :, [0, 2, 1]].reshape(len(d), 6)
    for split in ("teams", "maps"):
        folds = []
        for fold in range(8):
            tr, te = partition(d, fold)
            if split == "teams":
                folds.append((tr, te))
            else:
                for name in sorted(d.iloc[te]["map"].unique()):
                    folds.append((tr[d.iloc[tr]["map"].to_numpy() != name], te[d.iloc[te]["map"].to_numpy() == name]))
        offsets = {}
        for key in ("now", "recent", "swapped"):
            z = extra["now"] if key == "now" else extra["recent"]
            offsets[key] = {}
            for task, target in [
                ("change", np.where(y < 3, y != 1, -1)),
                ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
            ]:
                out = np.full(n, np.nan)
                for tr, te in folds:
                    v = z
                    if key == "swapped":
                        v = z.copy()
                        v[te] = swapped[te]
                    out[te] = fit_offsets(d, x, v, target, tr, te)
                assert np.isfinite(out).all()
                offsets[key][task] = out
            print(split, key, flush=True)
        for block, prefix, modes in [("initial", "substitute", MODES), ("fresh", "routeconfirm", REPEAT)]:
            a = np.load(DEST / f"{prefix}-partial.npy")[:, :, [0, 2]].sum(2)
            p = np.load(DEST / f"{prefix}-altered.npy", mmap_mode="r")[:, :, modes.index("routes"), :10].astype(float)
            q = update(base, adjusted(a, p, live)["probability"])
            q[:, :3] *= gate[:, :3].sum(1, keepdims=True) / q[:, :3].sum(1, keepdims=True)
            q[:, 3:] = gate[:, 3:]
            models = {k: apply(q, v) for k, v in offsets.items()}
            for task in ("change", "direction"):
                models[task] = apply(q, {**offsets["now"], task: offsets["recent"][task]})
            if split == "teams":
                np.save(DEST / f"recentmark-{block}.npy", models["recent"])
            for ctrl, key in [("now", "recent"), ("now", "change"), ("now", "direction"), ("swapped", "recent")]:
                old, new = models[ctrl], models[key]
                np.testing.assert_allclose(new.sum(1), 1, atol=1e-6)
                loss = ((new - truth) ** 2).sum(1)
                ref = ((old - truth) ** 2).sum(1)
                diff = ref - loss
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                ratio = (new[np.arange(n), y[:n]] + 1e-10) / (old[np.arange(n), y[:n]] + 1e-10)
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        control=ctrl,
                        recipe=key,
                        reference=w @ ref,
                        brier=w @ loss,
                        log_gain=w @ np.log(ratio),
                        maps=(by > 0).sum(),
                        stable=w @ (stable * diff),
                        ten=w @ (live.all(1) * diff),
                        **interval(dev, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "recentmark.csv", index=False)


if __name__ == "__main__":
    main()
