"""Measure how much timing the end of preplant explains sampling bias.

At each held pause the GPU estimates two probability distributions,
one per possible winner, over the number of additional eligible pauses.
Integrate 1/(elapsed count + future count) before taking their log ratio.
The regular forecast uses the whole event sequence from islemix.
Also try a changed event model under the same sampling adjustment.
The target round weights are used in evaluation only. Compare to the
original scores with every pause weighted equally and to a fixed first
pause in each round. Length diagnostics condition on the actual outcome
solely for scoring the corresponding probability distribution.
All forecasts are development-only. Intervals resample held series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from jettyclock16 import KEYS, SPLITS, STEPS, labels, path
from jettyearly16 import archive
from jettyscore16 import archive as source
from order16 import weights
from scipy.special import expit, logit
from tidetail16 import intervals


def build(frame, split, z):
    r = z["r"]
    elapsed, left, more = labels(frame)
    # All rounds containing a test pause are held as units.
    assert np.all(np.diff(r) > 0)
    weights_if = 1.0 / (elapsed[:, None] + np.arange(21))
    with np.load(OUT / f"jettyearly-{split}-win-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        old = dict(f)
    win = {k: old[k] for k in ("both200", "roster", "weighted", "weighted_state", "weighted_passage")}
    anchor = logit(win["both200"])
    w = z["offset_weighted"]
    pair = {}
    with np.load(source(split)) as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(f["win_both200"], win["both200"], atol=1e-7)
        for k in ("smooth", "chain", "joint220", "separate220", "early_duel", "trigger"):
            pair[k] = logit(f["win_" + k])
            win["weighted_" + k] = expit(pair[k] + w)
    # Forecasts complete before scoring by observed winner.
    conditional = {}
    for key in KEYS:
        with np.load(path(split, key)) as f:
            np.testing.assert_array_equal(r, f["r"])
            for t in STEPS:
                name = key + str(t)
                law = f["p" + str(t)].astype(float)
                cost = (law * weights_if[:, None, :]).sum(2)
                delta = np.log(cost[:, 1] / cost[:, 0])
                assert abs(delta[left == 0]).max() < 1e-6
                win[name] = expit(anchor + delta)
                win["mix_" + name] = expit(anchor + (w + delta) / 2)
                if t == 300:
                    win["reversed_" + name] = expit(anchor - delta)
                    win["chain_" + name] = expit(pair["chain"] + delta)
                conditional[name] = law
    for key in ("all300", "action300"):
        win["quiet_" + key] = np.where(z["alive"] == 10, win[key], win["weighted"])
    np.savez(OUT / f"jettylength-{split}-local.npz", r=r, **win)
    y = frame.win.to_numpy(int)
    errors = {"round": {k: (p - y) ** 2 for k, p in win.items()}}
    for target in ("remaining", "last", "inverse"):
        err = {}
        for k, law in conditional.items():
            p = law[np.arange(len(r)), y]
            if target == "remaining":
                err[k] = ((np.eye(21)[more] - p) ** 2).sum(1)
            if target == "last":
                err[k] = (p[:, 0] - (more == 0)) ** 2
            if target == "inverse":
                err[k] = ((p * weights_if).sum(1) - 1 / (elapsed + more)) ** 2
        errors[target] = err
    return win, errors, elapsed


def main():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(archive(split)) as f:
            z = dict(f)
        frame = d.iloc[z["r"]]
        win, errors, elapsed = build(frame, split, z)
        for task, bank in errors.items():
            scopes = dict(all=elapsed > 0)
            if task == "round":
                scopes.update(clock=elapsed > 0, first=elapsed == 1, intact=z["alive"] == 10, short=z["alive"] < 10)
            for scope, m in scopes.items():
                subset = frame.iloc[m]
                w = weights(subset) if task == "round" and scope != "clock" else np.full(len(subset), 1 / len(subset))
                if task == "round":
                    checks = [(ref, k) for ref in ("both200", "weighted") for k in bank if k != ref]
                    if scope in ("first", "short", "intact"):
                        checks = [
                            (a, b)
                            for a, b in checks
                            if a == "both200"
                            and b in ("roster", "weighted", "all300", "action300", "mix_action300", "weighted_chain")
                        ]
                else:
                    checks = [("roster300", k) for k in bank if k != "roster300"]
                diff = np.stack([bank[a][m] - bank[b][m] for a, b in checks], 1)
                ci = intervals(subset, w, diff)
                for i, (a, b) in enumerate(checks):
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            ref=a,
                            model=b,
                            n=len(subset),
                            base=w @ bank[a][m],
                            score=w @ bank[b][m],
                            gain=w @ diff[:, i],
                            **{k: v[i] for k, v in ci.items()},
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "jettylength.csv", index=False, float_format="%.10f")
    print(
        table.query("split=='strict' and task=='round' and scope=='all' and ref=='both200'")
        .iloc[:, :13]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
