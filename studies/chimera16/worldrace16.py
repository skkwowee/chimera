"""Evaluate joint future exchanges with all no-hit observations in the denominator."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from worlddata16 import panel
from worldedges16 import labels
from worldnet16 import fit


def run(split, steps, seeds):
    d, r, splits, arrays = panel()
    live = arrays[3]
    win = arrays[-1]
    truth = labels(r, live)
    base = Path("outputs/chimera16")
    with np.load(base / "crocoiteeuclasepoplinvalue-local.npz") as f:
        np.testing.assert_array_equal(f["y"], win)
        preds = dict(warp=f[split + "_warp"])
    conditional = {}
    a = np.arange(50) // 5
    b = (1 - a // 5) * 5 + np.arange(50) % 5
    active = live[:, a] & live[:, b]

    def diagnostic(mass):
        chance = mass / mass.sum(1, keepdims=True).clip(1e-15)
        obs = truth[:, :50, 0]
        return np.c_[((chance - obs) ** 2).sum(1), 1 - obs[np.arange(len(r)), mass.argmax(1)]]

    edge = arrays[2][:, a, b]
    conditional["aim"] = diagnostic(active * (0.01 + edge[:, :, 1]) * (0.01 + edge[:, :, 2]) * (1 + 5 * edge[:, :, 4]))
    logs = {}
    for mode in ["world", "directed", "disconnected", "wrong"]:
        pair = None if mode == "world" else truth
        z = np.mean([fit(arrays, r, splits[split], mode, seed, steps, pairs=pair) for seed in seeds], 0)
        preds[mode] = z[:, 0]
        if pair is not None:
            p = z[:, 1:].reshape(truth.shape)
            np.testing.assert_allclose(p[:, :, 0].sum(1), 1, atol=1e-6)
            mass = p[:, :, 0]
            conditional[mode] = diagnostic(mass[:, :50])
            obs = truth[:, :, 0]
            race = ((mass - obs) ** 2).sum(1)
            hit = (mass[:, 50] - obs[:, 50]) ** 2
            joint = ((mass[:, :, None] * p[:, :, 1:]).sum(1) - (obs[:, :, None] * truth[:, :, 1:]).sum(1)) ** 2
            if mode == "directed":
                tr, te = splits[split]
                weights = tr / np.bincount(r)[r]
                true = (obs[:, :, None] * truth[:, :, 1:]).sum(1)
                rate = (weights @ true / (weights @ (1 - obs[:, 50]))[:, None])[te]
                null = (1 - mass[:, 50, None]) * rate
                response = dict(pred=joint, rate=(null - true) ** 2)
            logs[mode] = np.c_[race, hit, joint]
        print(split, mode, flush=True)
    preds["oldblend"] = (preds["world"] + preds["warp"]) / 2
    preds["wrongblend"] = (preds["wrong"] + preds["warp"]) / 2
    preds["blend"] = (preds["directed"] + preds["warp"]) / 2
    preds["update"] = (preds["warp"] + 0.5 * (preds["directed"] - preds["world"])).clip(0.001, 0.999)
    losses = {k: ((p - win) ** 2)[:, None] for k, p in preds.items()}
    rows = []
    tests = [("directed", k) for k in ["world", "disconnected", "wrong", "warp"]] + [
        ("blend", "warp"),
        ("blend", "oldblend"),
        ("blend", "wrongblend"),
        ("update", "warp"),
    ]
    compare(rows, d, r, r >= 0, 0, "all", split, losses, tests, ["win"])
    for scope, mask in dict(all=r >= 0, multi=live.sum(1) > 2).items():
        compare(
            rows,
            d,
            r,
            mask,
            128,
            scope,
            split,
            logs,
            [("directed", "wrong"), ("directed", "disconnected")],
            ["pair", "any_hit", "support", "kill", "trade"],
        )
    selected = (truth[:, 50, 0] == 0) & (truth[:, :50, 0].max(1) == 1) & (live.sum(1) > 2)
    compare(
        rows,
        d,
        r,
        selected,
        128,
        "unique_hit_multiple_pairs",
        split,
        conditional,
        [("directed", "wrong"), ("directed", "aim")],
        ["pair_given_hit", "top1_error"],
    )
    compare(
        rows,
        d,
        r,
        r >= 0,
        128,
        "same_hit_probability",
        split,
        response,
        [("pred", "rate")],
        ["support", "kill", "trade"],
    )
    frame = pd.DataFrame(rows)
    frame["seeds"] = "-".join(map(str, seeds))
    frame["steps"] = steps
    print(frame.head(11).to_string(index=False))
    frame.to_csv(base / f"worldrace16_{split}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["maps", "strict", "teams"], default="maps")
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 43])
    run(**vars(p.parse_args()))
