"""Keep the probability of two losses fixed and update only who loses second."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, angles
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from repeatvalue16 import fan, fit
from replyrisk16 import inputs, targets
from social16 import peer_index


def edges(h, permute=False):
    x = h[:, -1]
    live = x[..., 5] > 0
    dist, aim = angles(x)
    _, old = angles(h[:, -2])
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    now = seen[:, -1]
    kind, clip, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (clip > 0) & (reload == 0)
    near = np.exp(-dist / 700)
    z = np.stack(
        [
            near * aim,
            near * aim * ready[:, :, None],
            now,
            now * ready[:, :, None],
            now & ~seen[:, -2],
            near * (aim - old),
            near * aim * (1 - x[:, None, :, 5] / 100),
        ],
        3,
    ).astype("f")
    contrast = z - z.transpose(0, 2, 1, 3)
    fields = []
    for a, b in zip(I, J, strict=True):
        ids = np.arange(10)
        mates = ids[(ids // 5 == a // 5) & (ids != a)]
        enemies = ids[(ids // 5 == b // 5) & (ids != b)]
        mask = live[:, mates, None] & live[:, None, enemies]
        edge = contrast[:, mates[:, None], enemies] * mask[..., None]
        if permute:
            remaining = live.copy()
            remaining[:, [a, b]] = False
            idx = peer_index(remaining)

            def shifted(src, tgt, idx=idx):
                src = src[None, :, None]
                dest = idx[:, None, tgt]
                row = np.arange(len(x))[:, None, None]
                s = now[row, src, dest]
                u = aim[row, src, dest]
                d = near[:, src[0], tgt]
                f = ready[:, src[0]]
                return np.stack(
                    [
                        d * u,
                        d * u * f,
                        s,
                        s * f,
                        s & ~seen[:, -2][row, src, dest],
                        d * (u - old[row, src, dest]),
                        d * u * (1 - x[:, None, tgt, 5] / 100),
                    ],
                    3,
                )

            edge = (shifted(mates, enemies) - shifted(enemies, mates).transpose(0, 2, 1, 3)) * mask[..., None]
        fields.append(np.column_stack([edge.max((1, 2)) + edge.min((1, 2)), edge.sum((1, 2)) / 4]))
    return np.stack(fields, 1)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    valid, _, base, extra, _ = inputs(d, h)
    r, e, k = targets(valid)
    sel = k > 0
    r, e, k = r[sel], e[sel], k[sel]
    same = np.isin(k, [3, 6])
    test = r < n
    support = np.dstack([base, extra])
    z = fan(h)
    pressure = edges(h)
    swapped = edges(h, True)
    peer = peer_index(h[:, -1, :, 5] > 0)
    shift = peer[:, I] * 5 + peer[:, J] % 5
    np.testing.assert_array_equal(np.take_along_axis(valid, shift, 1), valid)
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        pred = data["pred"]
        mass = np.load(OUT / f"readyorder-{split}-local.npz")["counts"][:, 3:7].reshape(n, 2, 2).sum(2)[:, ::-1]
        values = np.load(OUT / f"order-{split}-local.npz")["values"]
        effect = np.column_stack([values[:, 6] - values[:, 5], values[:, 3] - values[:, 4]])
        pairs = data["joint"].reshape(n, 2, 25)
        pairs = pairs / pairs.sum(2, keepdims=True).clip(min=1e-30)
        assert np.max(mass[pairs.sum(2) == 0], initial=0) < 1e-7
        for name, additional in (
            ("support", None),
            ("spacing", z[..., [2, 5]]),
            ("fan", z),
            ("pressure", pressure),
            ("combined", np.dstack([z, pressure])),
            ("fixed_geometry", np.dstack([z, swapped])),
            ("swapped_only", swapped),
            ("rotate", np.dstack([z, np.take_along_axis(pressure, shift[..., None], 1)])),
        ):
            x = support if additional is None else np.dstack([support, additional])
            p = np.full((n, 50), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                sel = np.isin(r, tr)
                m = fit(x[r[sel], e[sel]], same[sel])
                p[te] = m.predict_proba(x[te].reshape(-1, x.shape[-1]))[:, 1].reshape(-1, 50)
            p *= base[:n, :, 17]
            assert np.isfinite(p).all()
            loss = (p[r[test], e[test]] - same[test]) ** 2
            if name == "support":
                control = p
                ref = loss
            change = ((p - control).reshape(n, 2, 25) * pairs).sum(2)
            forecast = np.clip(pred + (change * mass * effect).sum(1), 0, 1)
            rows.append(
                dict(
                    split=split,
                    mode=name,
                    events=len(loss),
                    conditional=loss.mean(),
                    better=int((pd.Series(ref - loss).groupby(dev.series.to_numpy()[r[test]]).mean() > 0).sum()),
                    **score(forecast, y, w),
                    **interval(dev, w, (pred - y) ** 2 - (forecast - y) ** 2),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "crossside.csv", index=False)


if __name__ == "__main__":
    main()
