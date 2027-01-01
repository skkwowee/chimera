"""One opening probability distribution for 25 pairs, early/tied and quiet."""

import numpy as np
import pandas as pd
import torch
from worldrelaycrossing16 import OUT, first, fit, observations, threshold


def context(bank, x, i, j, line, proj, angle, fire):
    a, b = np.divmod(np.arange(25), 5)
    b += 5
    near = np.exp(-np.linalg.norm(x[:, a, :3] - x[:, b, :3], axis=2) / 600)

    def edges(v):
        return [v[:, a, b], v[:, b, a]]

    aim = np.exp(-angle / 16)
    base = [np.ones_like(near), near, *edges(aim), *edges(line), *edges(aim * line)]

    def design(offset=None, swap=False):
        cols = base.copy()
        if offset is not None:
            for v in [proj[:, offset], proj[:, offset + 1]]:
                cols.extend(edges(v))
                cols.extend(edges(v * aim))
        src = fire[:, 5 * (np.arange(10) // 5) + (np.arange(10) + 1) % 5] if swap else fire
        for h in range(2):
            cols.extend([src[:, a, h], src[:, b, h]])
        z = np.stack(cols, 2)
        out = np.zeros((len(x), 27, z.shape[2] + 2))
        out[:, :25, :-2] = z
        out[:, 25, -2] = 1
        out[:, :25, -1] = bank["forward"][:, 2, None]
        return out

    return (
        bank["forward"],
        np.minimum(i, j) * 5 + np.maximum(i, j) - 5,
        dict(current=design(), forward=design(0), reverse=design(2), swap=design(0, True)),
    )


def choice(x, y, w, masks, *, allowed=None):
    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float64)

    z = gpu(x)
    if allowed is not None:
        assert allowed[np.arange(len(y)), y].all()
        offset = gpu(np.where(allowed, 0.0, -np.inf))
    target = gpu(np.eye(x.shape[1])[y])
    pred = np.full((len(y), x.shape[1]), np.nan)
    for tr, te in masks:
        a = z[tr]
        b = target[tr]
        weight = gpu(w[tr])
        weight = weight / weight.mean()
        reg = torch.eye(x.shape[-1], device="cuda", dtype=a.dtype) * 2
        reg[0, 0] = reg[-2, -2] = 0.01
        beta = torch.zeros_like(reg[0])
        constraints = offset[tr] if allowed is not None else 0.0
        for _ in range(40):
            p = (a @ beta + constraints).softmax(1)
            g = a.flatten(0, 1).T @ ((p - b) * weight[:, None]).flatten() + reg @ beta
            center = a - (p[:, :, None] * a).sum(1, keepdim=True)
            h = center.flatten(0, 1).T @ (center * (p * weight[:, None])[:, :, None]).flatten(0, 1) + reg
            step = torch.linalg.solve(h, g)
            beta -= step / step.abs().max().clamp(min=1)
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        pred[te] = (z[te] @ beta + (offset[te] if allowed is not None else 0.0)).softmax(1).cpu().numpy()
    np.testing.assert_allclose(pred.sum(1), 1)
    return pred


def run():
    d, (base, selected, bank), lag, pair, _ = observations(range_grid=True, field=context)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, idx, count = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    label = d.opening_pair_label.to_numpy()
    y = np.where(lag > 192, 26, np.where((lag < 16) | (label < 0), 25, label))
    original = pair & (lag >= 16) & (lag <= 192)
    assert (original <= (selected == y)).all()
    print(
        "valid, early/tied, quiet, recovered", sum(y < 25), sum(y == 25), sum(y == 26), sum((selected == y) & ~original)
    )
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        p = fit(base, original, None, s, masks=masks, sample_weight=w)
        c = np.zeros(len(y), bool)
        for tr, te in masks:
            inner = fit(base[tr], original[tr], s[tr] % 4, s[tr], sample_weight=w[tr])
            c[te] = first(r[te], t[te], p[te], threshold(r[tr], inner, 6))
        print(split, "calls, angle, possible", c.sum(), sum(c & (selected == y)), sum(c & (y < 25)))
        for name, x in bank.items():
            probs = choice(x, y, w, masks)
            rank = np.argsort(-probs[:, :25], axis=1)[:, :2]
            hit = c & (rank[:, 0] == y)
            top2 = c & (rank == y[:, None]).any(1)
            loss = ((probs - np.eye(27)[y]) ** 2).sum(1)
            if name == "current":
                ref = loss
            low, high = np.quantile(boot(w * (loss - ref)) / boot(w), [0.025, 0.975])
            lo, hi = np.quantile(boot(hit.astype(int) - (c & (selected == y))), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=name,
                    brier=np.average(loss, weights=w),
                    delta=np.average(loss - ref, weights=w),
                    low=low,
                    high=high,
                    calls=c.sum(),
                    possible=sum(c & (y < 25)),
                    angle=sum(c & (selected == y)),
                    hits=hit.sum(),
                    expected=probs[c, :25].max(1).sum(),
                    top2=top2.sum(),
                    half=sum(hit & (lag >= 32)),
                    lead=np.median(lag[hit]),
                    gain_low=lo,
                    gain_high=hi,
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelaychoice16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
