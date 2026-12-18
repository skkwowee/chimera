"""Round correction from pre-cut yaw toward stepping enemies by current carrier status.

Blocked at onset, inside recorded radius. A different live enemy's bearing
at the same tick and preceding half-second changes are placebo controls.
Response is angular error reduction clipped to 90 degrees each direction.
"""

import numpy as np
import pandas as pd
from forkmix16 import OUT, development, fit, folds, inputs, interval, load_forecasts, score, weights


def design(ix, base):
    data = np.load(OUT / "pulsefeatures-local.npz")
    z = data["core"][ix, 25:, :6].reshape(-1, 5, 5, 6)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    assert (inv.sum(1) == 1).all()
    carrier = inv[:, None, :] > 0
    blocked = z[..., 2] > 0
    responses = {k: data[k][ix, 25:, 1].reshape(-1, 5, 5) for k in ("actual", "before", "bearing")}
    for v in responses.values():
        assert not v[~blocked].any()
    masks = dict(carrier=blocked & carrier, other=blocked & ~carrier)
    # CT distance to the region nearest this emitter by current directed route.
    dist = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    site = dist[:, :, :5].argmin(1)
    near = np.exp(-dist[np.arange(len(ix))[:, None], site, 5:].transpose(0, 2, 1) / 700)

    def pool(x, m):
        return (x * m).sum((1, 2)) / m.sum((1, 2)).clip(min=1)

    control = [base]
    for m in masks.values():
        control.extend([m.sum((1, 2)) / 5, pool(near, m)])
        control.extend(pool(z[..., j], m) for j in (3, 4, 5))
    common = np.column_stack(control)

    def turn(v, m):
        return np.column_stack([pool(v, m), pool(v > 0.15, m), pool(v * near, m)])

    fields = {"control": common}
    for k, v in responses.items():
        fields[k] = np.column_stack([common, *(turn(v, m) for m in masks.values())])
    for k, m in masks.items():
        fields[k] = np.c_[common, turn(responses["actual"], m)]
    return fields, masks, responses


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, x = inputs(d, h)
    test = ix[ix < n]
    fields, masks, responses = design(ix, x["both"])
    y = d.win.to_numpy()[ix]
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"forkmix-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], test)
        base = cache["both"]
        raw = {k: np.full(len(test), np.nan) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not np.intersect1d(tr, te).size
            for k, v in fields.items():
                raw[k][b] = fit(v, y, a, b)
        pred = {}
        for k, v in raw.items():
            assert np.isfinite(v).all()
            pred[k] = base.copy()
            pred[k][test] = np.clip(base[test] + 0.5 * (v - raw["control"]), 0, 1)
        for name, m in {"all": masks["carrier"] | masks["other"], **masks}.items():
            eval_mask = m & (ix < n)[:, None, None]
            idx = np.arange(n) if name == "all" else ix[eval_mask.any((1, 2))]
            frame = dev.iloc[idx]
            target = frame.win.to_numpy()
            w = weights(frame)
            stats = {k + "_deg": v[eval_mask].mean() * 90 for k, v in responses.items()}
            for a, b in [
                ("control", "actual"),
                ("before", "actual"),
                ("bearing", "actual"),
                ("control", "carrier"),
                ("control", "other"),
            ]:
                l = (pred[a][idx] - target) ** 2
                r = (pred[b][idx] - target) ** 2
                rows.append(
                    dict(
                        split=split,
                        sample=name,
                        windows=len(idx),
                        links=eval_mask.sum(),
                        **stats,
                        control=a,
                        model=b,
                        reference=w @ l,
                        brier=w @ r,
                        ece=score(pred[b][idx], target, w)["ece"],
                        **interval(frame, w, l - r),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "forkcue.csv", index=False)
    print(out[(out.control == "control") | (out["sample"] == "all")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
