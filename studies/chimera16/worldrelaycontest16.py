"""Competing damage and death outcomes for the first aligned pair."""

import numpy as np
import pandas as pd
import torch
from worldrelaycost16 import targets, train
from worldrelayinstant16 import OUT, readout


def contest(*args):
    features, _ = targets(*args)
    best = args[3]
    log, keys, clock, actor = args[-4:]
    rows = []
    for key, c, k, b in zip(keys, clock, actor, best, strict=True):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, w, gun, kind, hp = log[lo:hi].T
        dt = tick - c
        valid = (dt > 0) & ((w == k) | (w == b))
        row = []
        for event, horizon in [((kind == 0) & (hp > 0), 64), (kind == 1, 192)]:
            mask = valid & event & (dt <= horizon)
            first = dt[mask].min(initial=999)
            hit = mask & (dt == first)
            code = 0
            if hit.any():
                code = 3
                if hit.sum() == 1 and (gun[hit] == 1).all():
                    if (p[hit] == b).all() and (w[hit] == k).all():
                        code = 1
                    elif (p[hit] == k).all() and (w[hit] == b).all():
                        code = 2
            row.append((code, first, hit.sum() > 1))
        rows.append(row)
    return features, np.array(rows)


def run():
    d, k, _, _, (features, outcomes), _ = readout(contest)
    y = d.win.to_numpy() == (k < 5)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(y)))

    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    rows = []
    for event, values in zip(["damage", "death"], outcomes.transpose(1, 0, 2), strict=True):
        label, delay, ties = values.T
        print(event, np.bincount(label), np.bincount(label, weights=y), ties.sum())
        for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
            preds = np.full((8, len(d)), np.nan)
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
                assert tr.any() and not (tr & te).any()
                preds[:, te] = train(
                    gpu(features), gpu(y), gpu(np.eye(4)[label]), gpu(tr).bool(), gpu(te).bool(), contest=True
                )
            assert np.isfinite(preds).all()
            np.testing.assert_allclose(preds[4:].sum(0), 1, atol=1e-6)
            names = ["direct", "aux_only", "joint", "mix", "none", "responder", "killer", "other"]
            for m, ref in [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2), *((i, i) for i in range(4, 8))]:
                target = y if m < 4 else label == m - 4
                p = preds[m]
                loss = (p - target) ** 2
                diff = loss - (preds[ref] - target) ** 2
                lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
                call = p >= 0.5
                hit = call & target
                rows.append(
                    dict(
                        event=event,
                        split=split,
                        model=names[m],
                        ref=names[ref],
                        brier=loss.mean(),
                        baseline=((preds[ref] - target) ** 2).mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        n=len(y),
                        events=target.sum(),
                        calls=call.sum(),
                        expected=p[call].sum(),
                        hits=hit.sum(),
                        early=(hit & (delay >= 16)).sum() if m > 4 else np.nan,
                        lead=np.median(delay[hit]) if m > 4 and hit.any() else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    print(df[(df.split == "series") | ((df.model == "mix") & (df.ref == "direct"))].to_string(index=False))
    df.to_csv(OUT / "worldrelaycontest16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
