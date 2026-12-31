"""Forecast trade or no trade and name a surviving responder. Development only."""

import argparse

import numpy as np
import pandas as pd
import torch
from worldburstpair16 import events, rotate, tempo
from worldflashready16 import fire
from worldopenrisk16 import OUT, design, fit, load
from worldopenvalue16 import aggregate, trades


def joint(z, g, a, truth, series, fold, *, weight=1.0, seed=None, competing=False, sample_weight=None, slots=10):
    # One or two directions with ten player slots each and a zero residual logit.
    assert slots == 10 or (not competing and weight == 1 and seed is None)
    slots = 20 if competing else slots
    assert not competing or (weight == 1 and seed is None)
    n = len(series)
    x = torch.as_tensor(z, device="cuda", dtype=torch.float64)
    row = torch.as_tensor(g, device="cuda")
    slot = torch.as_tensor(a, device="cuda")
    target = torch.as_tensor(truth, device="cuda")
    pred = np.zeros((n, slots + 1))
    for f in np.unique(fold):
        test = fold == f
        train = ~np.isin(series, series[test])
        assert not (train & test).any()
        w = torch.zeros((x.shape[1], 2) if competing else x.shape[1], device="cuda", dtype=x.dtype, requires_grad=True)
        if seed is not None:
            with torch.no_grad():
                w.copy_(torch.as_tensor(np.random.default_rng(seed).normal(0, 0.3, len(w)), device=w.device))
        scale = None
        if sample_weight is not None:
            assert weight == 1
            scale = torch.as_tensor(sample_weight[train], device=x.device, dtype=x.dtype)
            scale = scale / scale.mean()
        opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe", tolerance_change=1e-10)

        def logits(w=w):
            out = x.new_full((n, slots + 1), -torch.inf)
            out[:, slots] = 0
            scores = x @ w
            if competing:
                out[row, slot] = scores[:, 0]
                out[row, slot + 10] = scores[:, 1]
            else:
                out[row, slot] = scores
            return out

        def closure(opt=opt, logits=logits, w=w, train=train, scale=scale):
            opt.zero_grad()
            raw = logits()[train]
            labels = target[train]
            if scale is not None:
                loss = (torch.nn.functional.cross_entropy(raw, labels, reduction="none") * scale).sum()
            elif weight == 1:
                loss = torch.nn.functional.cross_entropy(raw, labels, reduction="sum")
            else:
                pos = labels != 10
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    raw[:, :10].logsumexp(1), pos.to(x.dtype), reduction="sum"
                )
                if weight:
                    loss = loss + weight * torch.nn.functional.cross_entropy(
                        raw[pos, :10], labels[pos], reduction="sum"
                    )
            loss = loss + w[1:].square().sum() + 0.005 * w[0].square().sum()
            loss.backward()
            return loss

        opt.step(closure)
        closure()
        assert w.grad.abs().max().item() < 0.02
        with torch.no_grad():
            held = logits()[test]
            probs = held.softmax(1)
            torch.testing.assert_close(held[:, :slots].logsumexp(1).sigmoid(), probs[:, :slots].sum(1))
            pred[test] = probs.cpu().numpy()
    np.testing.assert_allclose(pred.sum(1), 1)
    return pred


def main(*, weights=False, extension=None, with_state=False, with_history=False):
    d, x, k, age, stop = load()
    live = x[:, 5, :, 5] > 0
    valid = (live == (x[:, 1, :, 5] > 0)).all(1) & (live == (x[:, 3, :, 5] > 0)).all(1)
    u, a = np.where(((stop > 32) & valid)[:, None] & live & (np.arange(10) // 5 != k[:, None] // 5))
    take, g = np.unique(u, return_inverse=True)
    frame = d.iloc[take].reset_index(drop=True)
    n = len(take)
    y = trades(d, k, stop, u, a)
    assert (np.bincount(g, weights=y) <= 1).all()
    truth = np.full(n, 10)
    truth[g[y]] = a[y]
    event = truth != 10
    count = np.bincount(g)
    assert (count <= 4).all()
    now = x[take, 5]
    b = k[u]
    _, _, _, bank = design(frame, x[take, 3], now, k[take], age[take] + 32, candidates=(g, a))
    base = bank["base"]
    ready = (base[:, -1] > 0) & (base[:, 4] == 0) & (now[g, a, 14] < 0.1)
    geom = np.c_[bank["motion"], ready, ready * base[:, 2]]
    shots, hp = events(frame, fire(frame))
    clock = tempo(shots)

    def actions(i):
        return np.c_[clock[g, i], hp[g, i, b], hp[g, b, i]]

    own = actions(a)
    peer = rotate(live[take])[g, a]
    assert live[take][g, peer].all()
    sums = np.zeros((n, own.shape[1]))
    np.add.at(sums, g, own)
    state = np.c_[geom, count[g], clock[g, b]]
    models = dict(
        geometry=geom,
        own=np.c_[state, own],
        support=np.c_[state, own, sums[g] - own],
        swap=np.c_[state, actions(peer), sums[g] - actions(peer)],
    )
    if extension is not None:
        extra = (now, age[take] + 32) if with_state else ()
        if with_history:
            assert with_state
            extra += (x[take, 1], x[take, 3])
        return extension(frame, k[take], stop[take], g, a, truth, models, *extra)
    series = frame.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"].to_numpy(), return_inverse=True)[1])]:
        if weights:
            wrong = truth.copy()
            wrong[g[y]] = peer[y]
            np.testing.assert_array_equal(wrong != truth, event & (count > 1))
            predictions = {}
            for name, weight, seed in [
                ("support", 1, None),
                ("binary_only", 0, None),
                ("binary_17", 0, 17),
                ("binary_31", 0, 31),
                ("quarter", 0.25, None),
                ("half", 0.5, None),
                ("double", 2, None),
                ("wrong", 1, None),
            ]:
                predictions[name] = joint(
                    models["support"], g, a, wrong if name == "wrong" else truth, series, fold, weight=weight, seed=seed
                )
        else:
            predictions = {name: joint(z, g, a, truth, series, fold) for name, z in models.items()}
        # Replace only the team probability. Retain the same conditional player distribution.
        team = fit(np.c_[aggregate(models["support"], g, n), sums], event, fold, series)
        q = predictions["support"].copy()
        q[:, :10] *= (team / q[:, :10].sum(1))[:, None]
        q[:, 10] = 1 - team
        predictions["direct"] = q
        for name, p in predictions.items():
            np.testing.assert_allclose(p.sum(1), 1)
            prob = p[:, :10].sum(1)
            actor = p[:, :10].argmax(1)
            exact = actor == truth
            err = (prob - event) ** 2
            ref = "support" if name in ("direct", "swap") else "own" if name == "support" else "geometry"
            if weights:
                ref = "support" if name == "direct" else "binary_only"
            diff = err - (predictions[ref][:, :10].sum(1) - event) ** 2
            totals = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(totals[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
            nll = -np.log(p[np.arange(n), truth]).mean()
            binary = -np.log(np.where(event, prob, 1 - prob)).mean()
            identity = -np.log(p[event, truth[event]] / prob[event]).mean()
            np.testing.assert_allclose(nll, binary + event.mean() * identity)
            multi = event & (count > 1)
            for cutoff in [0.1, 0.25, 0.5]:
                call = prob >= cutoff
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        ref=ref,
                        n=n,
                        events=event.sum(),
                        expected=prob.sum(),
                        brier=err.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        joint=nll,
                        binary=binary,
                        identity=identity,
                        multi=multi.sum(),
                        correct_multi=(multi & exact).sum(),
                        cutoff=cutoff,
                        calls=call.sum(),
                        false=(call & ~event).sum(),
                        named=(call & exact).sum(),
                        expected_calls=prob[call].sum(),
                        quarter=(call & exact & (stop[take] >= 48)).sum(),
                    )
                )
    filename = "worldteamtrade16_weights.csv" if weights else "worldteamtrade16_scores.csv"
    pd.DataFrame(rows).to_csv(OUT / filename, index=False, float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", action="store_true")
    main(weights=parser.parse_args().weights)
