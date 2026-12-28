"""Integrate mutually exclusive trade/repeat forecasts into responder win value. Development only."""

import argparse
from functools import partial

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldopenvalue16 import aggregate
from worldpreaim16 import fit
from worldrepeat16 import OUT, joint, main, targets


def evaluate(
    frame, k, stop, g, a, truth, models, now, age, *, controls=False, audit=None, round_audit=None, training_weight=None
):
    target = targets(frame, k, stop, g, a, truth)
    n = len(frame)
    row = np.arange(n)
    live = now[:, :, 5] > 0
    peer = rotate(live)
    side = k >= 5
    win = frame.win.to_numpy() == side
    np.testing.assert_array_equal(win[g], frame.win.to_numpy()[g] == (a < 5))
    state = [np.ones(n), side, age / 6400]
    number = []
    for mask in (np.arange(10) // 5 != k[:, None] // 5, np.arange(10) // 5 == k[:, None] // 5):
        use = mask & live
        number.append(use.sum(1))
        state.extend(
            [number[-1]]
            + [(use * now[:, :, c]).sum(1) / scale for c, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    state = np.column_stack(state)
    np.testing.assert_array_equal(number[0], np.bincount(g))
    z = models["support"]
    direct = np.c_[state, aggregate(z[:, 1:], g, n)]
    # Hypothetical event features are functions of current state and event slot only.
    code = np.arange(21)
    trade = (code < 10).astype(float)
    repeat = ((code >= 10) & (code < 20)).astype(float)
    flags = np.broadcast_to(np.stack([trade, repeat], 1), (n, 21, 2))
    context = np.c_[side, number[0] == 1, number[1] == 1, (number[0] - number[1]) / 4]
    rich = np.concatenate([flags, (flags[:, :, :, None] * context[:, None, None, :]).reshape(n, 21, -1)], 2)

    def casualty(slots):
        hp = now[row[:, None], slots, 5] / 100
        return np.concatenate([rich, flags * hp[:, :, None]], 2)

    slots = np.broadcast_to(code % 10, (n, 21))
    swaps = peer[row[:, None], slots]
    series = frame.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    weight = training_weight
    if round_audit is not None:
        rid = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        weight = 1 / np.bincount(rid)[rid]
        assert np.isclose(weight.sum(), 1778)
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"].to_numpy(), return_inverse=True)[1])]:
        p = joint(z, g, a, target, series, fold, competing=True, sample_weight=weight)
        solo = joint(z, g, a, truth, series, fold, sample_weight=weight)
        assert np.allclose(p.sum(1), 1)
        pred = dict(
            direct=fit(direct, win, fold, series, sample_weight=weight),
            state=fit(state, win, fold, series, sample_weight=weight),
        )

        def mix(features, weights, obs, alternate=None, fold=fold, base=direct):
            x = np.c_[base, features[row, obs]]
            _, beta = fit(x, win, fold, series, coefficients=True, sample_weight=weight)
            raw = (base * beta[:, : base.shape[1]]).sum(1)
            f = features if alternate is None else alternate
            branch = expit(raw[:, None] + (f * beta[:, None, base.shape[1] :]).sum(2))
            return (weights * branch).sum(1)

        pred["state_trade"] = mix(flags[:, :11, :1], solo, truth, base=state)
        pred["state_both"] = mix(flags, p, target, base=state)
        if round_audit is not None:
            round_audit(
                split,
                fold,
                series,
                z,
                g,
                a,
                target,
                solo,
                p,
                flags,
                state,
                mix,
                pred,
                win,
                now[row, k, 5],
                number,
                weight,
            )
            continue
        if audit is not None:
            audit(split, fold, series, z, g, a, target, solo, p, flags, state, mix, pred, win, now[row, k, 5], number)
            continue
        pred["trade"] = mix(flags[:, :11, :1], solo, truth)
        pred["both"] = mix(flags, p, target)
        pred["context"] = mix(rich, p, target)
        pred["actor_hp"] = mix(casualty(slots), p, target)
        pred["wrong_hp"] = mix(casualty(slots), p, target, casualty(swaps))
        if controls:
            from worldrepeataux16 import controls as neural

            second = np.where((target >= 10) & (target < 20), target - 10, 10)
            repeat_weights = joint(z, g, a, second, series, fold)
            pred["state_repeat"] = mix(flags[:, :11, :1], repeat_weights, second, base=state)
            pred.update(neural(z, state, g, a, target, win, series, fold))
        for name, v in pred.items():
            assert ((v > 0) & (v < 1)).all()
            err = (v - win) ** 2
            for ref in dict.fromkeys(
                [
                    "state" if name.startswith(("state_", "net_")) else "direct",
                    *(["state_both"] if name in ("state_repeat", "net_mix", "net_aux") else []),
                    dict(
                        state_trade="state",
                        state_repeat="state_trade",
                        net_direct="direct",
                        net_aux="net_direct",
                        net_mix="net_aux",
                        state_both="state_trade",
                        both="trade",
                        context="both",
                        actor_hp="context",
                        wrong_hp="actor_hp",
                    ).get(name, "direct"),
                ]
            ):
                diff = err - (pred[ref] - win) ** 2
                sums = np.bincount(ids, weights=diff)
                low, high = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        ref=ref,
                        n=n,
                        wins=win.sum(),
                        expected=v.sum(),
                        brier=err.mean(),
                        delta=diff.mean(),
                        low=low,
                        high=high,
                        logloss=-np.log(np.where(win, v, 1 - v)).mean(),
                    )
                )
    if audit is not None or round_audit is not None:
        return
    filename = "worldrepeatwin16_controls.csv" if controls else "worldrepeatwin16_scores.csv"
    pd.DataFrame(rows).to_csv(OUT / filename, index=False, float_format="%.10f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    main(extension=partial(evaluate, controls=parser.parse_args().controls), with_state=True)
