"""Does dependence improve a joint movement forecast with fixed marginals?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from pathbelief16 import history


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    key, _, choice, use = history(h)
    i, j = np.repeat(np.arange(5), 5), np.tile(np.arange(5, 10), 5)
    s = h[:, -2]
    dist = np.linalg.norm(s[:, i, :3] - s[:, j, :3], axis=2)
    r, e = np.where((dist < 1500) & use[:, i] & use[:, j])
    a, b = i[e], j[e]
    # Cross prior speed, braking and turn strata with pair proximity, sight and fire.
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -2]
    visible = view[r, a, b] | view[r, b, a]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2] > 0
    shot = fire[r, a] | fire[r, b]
    y = choice[r, a] * 4 + choice[r, b]
    rows = []
    for split in ("teams", "maps"):
        for detail in (False, True):
            scale = 8 if detail else 32
            bins = 128 // scale
            z = key[r, a] // scale * bins + key[r, b] // scale
            z = z * 8 + 4 * visible + 2 * shot + (dist[r, e] < 750)
            size = bins * bins * 8
            for alpha in (10, 100):
                p = np.zeros((len(r), 16))
                for _, _, tr, te in folds(d, split == "maps"):
                    train = np.isin(r, tr)
                    test = np.isin(r, te)
                    table = np.bincount(16 * z[train] + y[train], minlength=size * 16).reshape(-1, 16)
                    freq = table.reshape(-1, 4, 4)
                    px = (freq.sum(2) + 1) / (table.sum(1, keepdims=True) + 4)
                    py = (freq.sum(1) + 1) / (table.sum(1, keepdims=True) + 4)
                    regular = (px[:, :, None] * py[:, None, :]).reshape(-1, 16)
                    p[test] = ((table + alpha * regular) / (table.sum(1, keepdims=True) + alpha))[z[test]]
                np.testing.assert_allclose(p[r < n].sum(1), 1)
                q = p.reshape(-1, 4, 4)
                product = (q.sum(2)[:, :, None] * q.sum(1)[:, None, :]).reshape(-1, 16)
                for group, m in dict(all=r < n, visible=visible, shot=shot, quiet=~(visible | shot)).items():
                    idx = np.where(m & (r < n))[0]
                    for name, v in dict(joint=p, product=product).items():
                        prob = v[idx, y[idx]]
                        rows.append(
                            dict(
                                split=split,
                                detail=detail,
                                alpha=alpha,
                                group=group,
                                model=name,
                                pairs=len(idx),
                                brier=np.mean(1 - 2 * prob + (v[idx] ** 2).sum(1)),
                                logloss=-np.log(prob).mean(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "jointpath.csv", index=False)


if __name__ == "__main__":
    main()
