"""Do better sequence probabilities carry information about player advantage?

Score equal snapshots with fixed-prediction series bootstrap intervals.
Collapse the eleven paths to T-minus-CT changes from -2 to +2 players.
Only the two modeled kills contribute. A nonqualifying or censored path
counts as no modeled change for the corresponding event. This is a
truncated sequence score, not final roster change after five seconds.

Orthogonally split squared errors into side-symmetric and side-antisymmetric
terms. Symmetric terms cannot distinguish which side gains. The signed
count score instead cares only about expected net change. For a diagnostic
upper reference, also evaluate predictions after revealing the actual path.
These retrospective scores are not usable forecasts.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapreplychain16 import labels
from history16 import OUT, development, load_forecasts

FIRST = np.array([0, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1])
NET = np.array([0, 1, 2, 2, 0, 0, -1, -2, -2, 0, 0])
MIRROR = np.r_[0, 6:11, 1:6]


def losses(p, y, win, values):
    err = p - y
    even = 0.5 * (err + err[:, MIRROR])
    odd = err - even
    score = dict(
        paths=(err**2).sum(1),
        symmetric=(even**2).sum(1),
        direction=(odd**2).sum(1),
        net_classes=((err @ np.eye(5)[NET + 2]) ** 2).sum(1),
        net_count=(err @ NET) ** 2,
        first_count=(err @ FIRST) ** 2,
        second_count=(err @ (NET - FIRST)) ** 2,
        response_rate=(err @ abs(NET - FIRST)) ** 2,
        response_cross=2 * (err @ FIRST) * (err @ (NET - FIRST)),
        round=((p * values).sum(1) - win) ** 2,
        round_projection=((err * values).sum(1)) ** 2,
    )
    np.testing.assert_allclose(score["paths"], score["symmetric"] + score["direction"], atol=1e-12)
    np.testing.assert_allclose(
        score["net_count"], score["first_count"] + score["second_count"] + score["response_cross"], atol=1e-12
    )
    return score


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    killer, _, reply = labels(h)
    target = np.where(killer < 0, 0, 1 + reply + 5 * (killer // 5))
    rows = []
    for split in ("teams", "maps", "extra"):
        with np.load(OUT / f"gapreplymix-{split}-local.npz") as f:
            idx = f["r"]
            pred = {k: f[k] for k in f.files if k != "r"}
        np.testing.assert_array_equal(idx, np.flatnonzero((np.arange(len(d)) >= n) == (split == "extra")))
        with np.load(OUT / f"gapreplyvalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(idx, f["r"])
            values = f["conditional"]
        y = np.eye(11)[target[idx]]
        wins = d.win.to_numpy()[idx]
        pred["revealed_path"] = y
        scores = {k: losses(p, y, wins, values) for k, p in pred.items()}
        diff = setup(d, idx)
        for model, controls in [
            ("full", ["base", "wrong", "masked", "independent", "normalized"]),
            ("revealed_path", ["full"]),
        ]:
            for ctrl in controls:
                for task, v in scores[model].items():
                    ref = scores[ctrl][task]
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            control=ctrl,
                            task=task,
                            n=len(idx),
                            score=v.mean(),
                            reference=ref.mean(),
                            **diff(ref - v),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapreplynet.csv", index=False)
    print(
        table.query("control=='base' or (model=='revealed_path' and task=='round')")
        .pivot(index=["control", "task"], columns="split", values=["gain", "low", "high"])
        .round(7)
        .to_string()
    )


if __name__ == "__main__":
    main()
