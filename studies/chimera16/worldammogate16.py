"""Compare additive and multiplicative readiness at matched alert volume. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from worldammotiming16 import OUT, compare, evaluate, joint, main, test


def gated(z, g, dst, y, series, fold, stable, *, shared=False, start=0.0):
    n = len(y)
    x = torch.as_tensor(z, device="cuda", dtype=torch.float64)
    row, slot, target, state = [torch.as_tensor(a, device="cuda") for a in (g, dst, y, stable.astype(int))]
    result = np.zeros((n, 11))
    for f in np.unique(fold):
        held = fold == f
        train = ~np.isin(series, series[held])
        w = x.new_zeros(x.shape[1] + 2, requires_grad=True)
        with torch.no_grad():
            w[-2:] = start
        opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe", tolerance_change=1e-10)

        def predict(w=w):
            raw = x.new_full((n, 11), -torch.inf)
            raw[:, 10] = 0
            raw[row, slot] = x @ w[:-2]
            p = raw.softmax(1)
            gate = (w[-2:].mean().expand(n) if shared else w[-2:][state]).sigmoid()
            return torch.cat([p[:, :10] * gate[:, None], (1 - gate + gate * p[:, 10])[:, None]], 1)

        def closure(w=w, opt=opt, train=train, predict=predict):
            opt.zero_grad()
            p = predict()
            loss = (
                -p.gather(1, target[:, None])[train].log().sum()
                + w[1:-2].square().sum()
                + 0.005 * (w[0].square() + w[-2:].square().sum())
            )
            loss.backward()
            return loss

        opt.step(closure)
        closure()
        assert w.grad.abs().max().item() < 0.02
        result[held] = predict().detach().cpu().numpy()[held]
    np.testing.assert_allclose(result.sum(1), 1)
    return result


def assess(d, rid, s, stable, x, g, dst, y, t, block):
    n = len(y)
    active = y < 10
    assert (~stable & active).sum() == 2
    series = d.series.to_numpy()[rid]
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    z = np.c_[x, block[g]]
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"].to_numpy()[rid], return_inverse=True)[1])]:
        for name in ("history", "add", "gate"):
            if name == "gate":
                p = gated(z, g, dst, y, series, fold, stable)
            else:
                design = z if name == "history" else np.c_[z, stable[g]]
                p = joint(design, g, dst, y, series, fold)
            loss = -np.log(p[np.arange(n), y])
            q = p[:, :10].sum(1)
            confidence = p[:, :10].max(1)
            best = p[:, :10].argmax(1)
            if name == "history":
                base = loss
            if name == "add":
                additive = loss
            ref = additive if name == "gate" else base
            sums = np.bincount(ids, weights=loss - ref)
            lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
            rank = np.lexsort((s, -confidence, rid))
            pick = rank[np.r_[True, np.diff(rid[rank]) != 0]]
            assert len(pick) == len(d)
            for volume in (0.1, 0.2, 0.3):
                call = []
                for f in np.unique(fold):
                    pool = pick[fold[pick] == f]
                    call.extend(pool[np.argsort(-confidence[pool], kind="stable")[: round(volume * len(pool))]])
                call = np.asarray(call)
                good = call[y[call] == best[call]]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        reference="add" if name == "gate" else "history",
                        volume=volume,
                        shooters=n,
                        nll=loss.mean(),
                        delta=(loss - ref).mean(),
                        low=lo,
                        high=hi,
                        active_brier=((q - active) ** 2).mean(),
                        target_nll=-np.log(p[active, y[active]] / q[active]).mean(),
                        outside_expected=q[~stable].sum(),
                        outside_hits=active[~stable].sum(),
                        outside_selected=(~stable[call]).sum(),
                        outside_correct=(~stable[good]).sum(),
                        calls=len(call),
                        expected=confidence[call].sum(),
                        hits=len(good),
                        false=len(call) - len(good),
                        quarter=(t[good] >= 16).sum(),
                        half=(t[good] >= 32).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldammogate16_scores.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    return compare(
        d,
        now,
        *args,
        extension=partial(evaluate, now=now, with_time=True, extension=partial(test, extension=assess)),
        all_pairs=True,
    )


if __name__ == "__main__":
    main(extension=run)
