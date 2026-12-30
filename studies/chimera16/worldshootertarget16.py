"""Per-shooter first opposing firearm hit within one second. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldlinehit16 import OUT, compare, fit, main
from worldteamtrade16 import joint


def conditional(x, g, dst, y, series, fold):
    z = torch.as_tensor(x, device="cuda", dtype=torch.float64)
    row = torch.as_tensor(g, device="cuda")
    col = torch.as_tensor(dst, device="cuda")
    target = torch.as_tensor(y, device="cuda")
    out = np.zeros((len(y), 10))
    for f in np.unique(fold):
        test = fold == f
        tr = ~np.isin(series, series[test]) & (y < 10)
        w = z.new_zeros(z.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

        def logits(w=w):
            raw = z.new_full((len(y), 10), -torch.inf)
            raw[row, col] = z @ w
            return raw

        def closure(opt=opt, tr=tr, w=w, logits=logits):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(logits()[tr], target[tr], reduction="sum") + w.square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        closure()
        assert w.grad.abs().max().item() < 0.02
        out[test] = logits()[test].detach().softmax(1).cpu().numpy()
    np.testing.assert_allclose(out.sum(1), 1)
    return out


def evaluate(d, k, r, src, dst, first, open_line, x, *, features=None):
    rows = []
    groups, g = np.unique(10 * r + src, return_inverse=True)
    rid = groups // 10
    n = len(groups)
    time = np.full(n, 99)
    np.minimum.at(time, g, first)
    earliest = (time[g] == first) & (first < 99)
    hits = np.bincount(g[earliest], minlength=n)
    unique = earliest & (hits[g] == 1)
    y = np.full(n, 10)
    y[g[unique]] = dst[unique]
    active = y < 10
    print("shooters, unique, ties", n, active.sum(), (hits > 1).sum())
    series = d.series.to_numpy()[rid]
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    extra = features(d, k, r, src, dst, x) if features else {}
    peak = np.zeros((n, x.shape[1]))
    np.maximum.at(peak, g, x)
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"].to_numpy()[rid], return_inverse=True)[1])]:
        p = joint(x, g, dst, y, series, fold)
        q = 1 - p[:, 10]
        cond = p[:, :10] / q[:, None]
        models = [("joint", q, cond)]
        if features:
            for name, values in extra.items():
                pred = joint(np.c_[x, values], g, dst, y, series, fold)
                prob = 1 - pred[:, 10]
                models.append((name, prob, pred[:, :10] / prob[:, None]))
        else:
            who = conditional(x, g, dst, y, series, fold)
            gated = fit(peak, active, fold, series)
            models.extend([("replace_target", q, who), ("replace_shooter", gated, cond), ("separate", gated, who)])
        for name, prob, choice in models:
            mass = prob[:, None] * choice
            best = mass.argmax(1)
            confidence = mass.max(1)
            shooter_loss = -(np.where(active, np.log(prob), np.log1p(-prob)))
            target_loss = -np.log(choice[active, y[active]])
            loss = shooter_loss.copy()
            loss[active] += target_loss
            if name == "joint":
                ref = loss
                np.testing.assert_allclose(loss, -np.log(p[np.arange(n), y]))
            sums = np.bincount(ids, weights=loss - ref)
            lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
            rank = np.lexsort((groups, -confidence, rid))
            pick = rank[np.r_[True, np.diff(rid[rank]) != 0]]
            assert len(pick) == len(d)
            for volume in (0.1, 0.2, 0.3):
                call = []
                for f in np.unique(fold):
                    pool = pick[fold[pick] == f]
                    call.extend(pool[np.argsort(-confidence[pool], kind="stable")[: round(len(pool) * volume)]])
                call = np.asarray(call)
                good = call[best[call] == y[call]]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        volume=volume,
                        shooters=n,
                        active=active.sum(),
                        ties=(hits > 1).sum(),
                        nll=loss.mean(),
                        delta=(loss - ref).mean(),
                        low=lo,
                        high=hi,
                        shooter_nll=shooter_loss.mean(),
                        target_nll=target_loss.mean(),
                        target_correct=(best == y).sum(),
                        calls=len(call),
                        expected=confidence[call].sum(),
                        shooter_correct=active[call].sum(),
                        hits=len(good),
                        false=len(call) - len(good),
                        quarter=(time[good] >= 16).sum(),
                        half=(time[good] >= 32).sum(),
                    )
                )
    out = "worldshooterready16" if features else "worldshootertarget16"
    pd.DataFrame(rows).to_csv(OUT / f"{out}_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=partial(compare, extension=evaluate, all_pairs=True))
