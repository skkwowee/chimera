"""Does losing a spatial connector carry additional information before the plant?"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context
from reliability16 import score
from sklearn.linear_model import LogisticRegression
from social16 import peer_index

# isort: split
from firstweight15 import interval
from swing15 import weights


def radius(dist, live):
    pair = live[:, :, None] & live[:, None, :]
    path = np.where(pair, dist, np.inf)
    for k in range(5):
        path = np.minimum(path, np.maximum(path[:, :, k, None], path[:, None, k, :]))
    return np.where(pair, path, 0).max((1, 2))


def structure(x, live, route=False):
    pos = x[:, 5:, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    if route:
        dist = np.load(OUT / "ctpaths-local.npy")
    before = radius(dist, live)
    after = np.column_stack([radius(dist, live & (np.arange(5) != k)) for k in range(5)])
    rise = (after - before[:, None]).clip(min=0)
    assert not rise[~live].any()
    other = live[:, None, :] & ~np.eye(5, dtype=bool)
    near = np.where(other, dist, np.inf).min(2)
    avg = (dist * other).sum(2) / other.sum(2).clip(min=1)
    return before, rise, near, avg


def run(route):
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    y = d.win.to_numpy(float)
    x = h[:, -1]
    alive = x[..., 5] > 0
    live = alive[:, 5:]
    eligible = (live.sum(1) >= 3) & (x[:, 0, 13] == 0)
    when = np.load(OUT / "outcomes-local.npz")["when"]
    t = np.where(when > 0, when, 999)
    earliest = t.min(1)
    lost = t.argmin(1) - 5
    first = eligible & (earliest <= 320) & (lost >= 0) & ((t == earliest[:, None]).sum(1) == 1)
    radius0, rise, near, avg = structure(x, live, route)
    rows = np.flatnonzero(first[:n])
    if not route:
        assert (
            eligible[:n].sum(),
            len(rows),
            (rise[rows, lost[rows]] > 1).sum(),
            (rise[:n][eligible[:n]] > 1).sum(),
        ) == (
            9715,
            1038,
            377,
            16653,
        )
    print("Eligible, first CT, positive rise", eligible[:n].sum(), len(rows), (rise[rows, lost[rows]] > 1).sum())
    gap = np.linalg.norm(x[:, 5:, None, :3] - x[:, None, :5, :3], axis=-1)
    pressure = (np.exp(-gap / 800) * alive[:, None, :5]).max(2)
    spot = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -1].any(1)[:, 5:]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any((1, 2))[:, 5:]
    _, state, _ = context(d, h)
    common = np.column_stack([state, radius0 / 1000, rise.max(1) / 1000, rise.sum(1) / 1000])
    personal = np.stack(
        [x[:, 5:, 5] / 100, x[:, 5:, 7] / 5000, np.minimum(near, 5000) / 1000, avg / 1000, pressure, spot, hit], -1
    )
    point = np.concatenate([np.broadcast_to(common[:, None, :], (*live.shape, common.shape[1])), personal], axis=2)
    idx = peer_index(alive)[:, 5:] - 5
    swapped = np.take_along_axis(rise, idx, 1)
    np.testing.assert_array_equal(np.sort(swapped, 1), np.sort(rise, 1))
    features = {"control": point}
    for key, z in (("person", rise), ("peer", swapped)):
        features[key] = np.dstack([point, z / 1000, z * pressure / 1000, z > 1])
    entries = []
    for split in ("teams", "maps"):
        values = {key: np.full((n, 5), np.nan) for key in features}
        for _, _, tr, te in folds(d, split == "maps"):
            a = tr[first[tr]]
            assert not np.intersect1d(a, te).size
            for key, v in features.items():
                model = LogisticRegression(C=0.3, max_iter=300).fit(v[a, lost[a]], y[a])
                values[key][te] = model.predict_proba(v[te].reshape(-1, v.shape[-1]))[:, 1].reshape(len(te), 5)
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        race = raw[..., 21] * alive[:n]
        np.testing.assert_allclose(race.sum(2) + raw[:, :, 0, 22], 1, atol=2e-6)
        risk = race.mean(0)[:, 5:] * eligible[:n, None]
        base = np.load(OUT / f"order-{split}-local.npz")["behavior"]
        pred = {}
        for key, v in values.items():
            assert np.isfinite(v).all()
            pred[key] = np.clip(base + (risk * (v - values["control"])).sum(1), 0, 1)
            np.testing.assert_array_equal(pred[key][~eligible[:n]], base[~eligible[:n]])
        uniform = live[:n] * risk.sum(1, keepdims=True) / live[:n].sum(1, keepdims=True).clip(min=1)
        np.testing.assert_allclose(uniform.sum(1), risk.sum(1), atol=1e-12)
        pred["uniform"] = np.clip(base + (uniform * (values["person"] - values["control"])).sum(1), 0, 1)
        for task, ix in (("conditional", rows), ("preplant", np.flatnonzero(eligible[:n])), ("all", np.arange(n))):
            frame = dev.iloc[ix]
            w = weights(frame)
            for ref in ("control", "peer", "uniform"):
                if task == "conditional" and ref == "uniform":
                    continue
                if task == "conditional":
                    p = values["person"][ix, lost[ix]]
                    q = values[ref][ix, lost[ix]]
                else:
                    p = pred["person"][ix]
                    q = pred[ref][ix]
                a, b = (q - y[ix]) ** 2, (p - y[ix]) ** 2
                entries.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        windows=len(ix),
                        reference=w @ a,
                        **score(p, y[ix], w),
                        **interval(frame, w, a - b),
                    )
                )
        np.savez(OUT / f"connector-{int(route)}-{split}-local.npz", **pred)
    table = pd.DataFrame(entries)
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-12)
    print(
        table[["split", "task", "control", "windows", "reference", "brier", "gain", "lower", "upper", "improved"]]
        .round(7)
        .to_string(index=False)
    )
    return table.assign(distance="route" if route else "direct")


if __name__ == "__main__":
    pd.concat([run(False), run(True)]).to_csv(OUT / "connector.csv", index=False)
