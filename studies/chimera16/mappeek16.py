"""Forecast one-second firearm injuries from newly opened or closed static map angles."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from maprisk16 import inputs
from order16 import interval, weights


def features(d, h, r, j, x, mask_missing=True):
    z = np.load(OUT / "mapopen-local.npz")
    np.testing.assert_array_equal(z["x"][:, :4], x[:, :4])
    assert (h[r, -3:, j, 5] > 0).all()
    pos = h[r, -3:, j, :3].copy()
    pos[:, :, 2] += 45 - 14 * h[r, -3:, j, 11]
    delta = np.diff(pos, axis=1)
    step = np.linalg.norm(delta[:, :, :2], axis=2)
    height = delta[:, :, 2]
    motion = np.c_[inputs(d, h, r, j, mask_missing), x[:, :4], step, height, abs(height), step > 1, z["x"][:, [4, 11]]]
    return dict(
        motion=motion,
        recent=np.c_[motion, x[:, 4:10]],
        prior=np.c_[motion, x[:, 10:]],
        opened=np.c_[motion, x[:, 4:7]],
        closed=np.c_[motion, x[:, 7:10]],
        back=np.c_[motion, z["x"][:, 12:]],
        ahead=np.c_[motion, z["x"][:, 5:11]],
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z = np.load(OUT / "mappast-local.npz")
    r, j, x = z["r"], z["j"], z["x"]
    np.testing.assert_array_equal([r, j], np.where(h[:, -1, :, 5] > 0))
    variants = features(d, h, r, j, x)
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    y = (t > 0) & (t <= 64)
    count = (r < n).sum()
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = (~fire.any(1)) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    moving = np.load(OUT / "mapopen-local.npz")["x"][:, 11] > 0
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(count, np.nan) for key in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for key, v in variants.items():
                pred[key][b] = fit(v, y, a, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"mappeek-{split}-local.npz", r=r[:count], j=j[:count], **pred)
        for scope, mask in dict(all=r < n, quiet=quiet, moving=moving, blocked_or_still=~moving).items():
            ix = np.flatnonzero(mask & (r < n))
            frame = d.iloc[r[ix]].reset_index(drop=True)
            w = weights(frame)
            for key, ctrl in [(k, "motion") for k in variants if k != "motion"] + [
                ("recent", "prior"),
                ("recent", "back"),
                ("recent", "ahead"),
            ]:
                p, q = pred[key][ix], pred[ctrl][ix]
                target = y[ix]
                loss = (target - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        n=len(ix),
                        events=target.sum(),
                        rate=w @ target,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(frame, w, (target - q) ** 2 - loss),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mappeek.csv", index=False)
    print(out.query("scope=='all' or (model=='recent' and control=='motion')").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
