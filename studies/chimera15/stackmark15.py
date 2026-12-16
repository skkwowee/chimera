"""Test overlap between individual route sensitivity, time and current replay state."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from markshift15 import fit_offsets, update
from routecontrast15 import MODES, REPEAT, adjusted
from sixscene15 import update as combine
from swing15 import DEST, load_forecasts, partition, weights


def inputs():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    np.testing.assert_array_equal(labels, y[: len(dev)])
    age = np.load(DEST / "clock_local.npy")[:, 0]
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy", "motion")] + [age])
    return d, h, y, dev, m, x


def offsets(d, x, y, extra, folds):
    n = sum(len(te) for _, te in folds)
    shifts = {}
    for key, t in [
        ("change", np.where(y < 3, y != 1, -1)),
        ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
        ("win", d.win.to_numpy()),
    ]:
        out = np.full(n, np.nan)
        for tr, te in folds:
            out[te] = fit_offsets(d, x, extra, t, tr, te)
        assert np.isfinite(out).all()
        shifts[key] = out
    return shifts


def apply(base, shifts):
    return update(update(base, shifts["change"], "change"), shifts["direction"], "direction")


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")
    now = obs[:, -1, :, 0].reshape(len(d), 2, 5).sum(2)
    shifts = offsets(d, x, y, now, [partition(d, i) for i in range(8)])
    gate = np.load(DEST / "clockgate-teams-exact-mass.npy")
    base = construct(m["candidate"])["both"]
    live = h[:n, -1, :, 5] > 0
    stable = ((h[:n, :, :, 5] > 0) == live[:, None]).all((1, 2))
    w = weights(dev)
    truth = np.eye(5)[y[:n]]
    rows = []
    for block, prefix, modes in [("initial", "substitute", MODES), ("fresh", "routeconfirm", REPEAT)]:
        a = np.load(DEST / f"{prefix}-partial.npy")[:, :, [0, 2]].sum(2)
        p = np.load(DEST / f"{prefix}-altered.npy", mmap_mode="r")[:, :, modes.index("routes"), :10].astype(float)
        fixed = adjusted(a, p, live)["probability"]
        models = {"original": combine(base, a)}
        for key, v in [("clock", a), ("clockroute", fixed)]:
            q = combine(base, v)
            q[:, :3] *= gate[:, :3].sum(1, keepdims=True) / q[:, :3].sum(1, keepdims=True)
            q[:, 3:] = gate[:, 3:]
            models[key] = q
            models[key + "mark"] = apply(q, shifts)
            np.testing.assert_allclose(models[key + "mark"][~now[:n].any(1)], q[~now[:n].any(1)], atol=1e-6)
        for q in models.values():
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
            assert q.min() >= 0
        for ref, key in [
            ("original", "clockroutemark"),
            ("clockmark", "clockroutemark"),
            ("clockroute", "clockroutemark"),
            ("clock", "clockmark"),
            ("original", "clockmark"),
        ]:
            loss = ((truth - models[key]) ** 2).sum(1)
            initial = ((truth - models[ref]) ** 2).sum(1)
            diff = initial - loss
            ratio = (models[key][np.arange(n), y[:n]] + 1e-10) / (models[ref][np.arange(n), y[:n]] + 1e-10)
            by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
            rows.append(
                dict(
                    block=block,
                    control=ref,
                    recipe=key,
                    reference=w @ initial,
                    brier=w @ loss,
                    log_gain=w @ np.log(ratio),
                    stable=w @ (diff * stable),
                    ten=w @ (diff * live.all(1)),
                    maps=(by > 0).sum(),
                    **interval(dev, w, diff),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "stackmark.csv", index=False)


if __name__ == "__main__":
    main()
