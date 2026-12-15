"""Compare timing supervision by seed block and decompose change loss by observed path."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from countpath15 import MODES as PATHS
from integrate15 import summary
from interval15 import MODES as INTERVALS
from latepair15 import MODES as LATE
from onset15 import MODES as ONSET
from sixscene15 import change, update
from splittime15 import MODES as SPLITS
from swing15 import DEST, load_forecasts, weights
from timing15 import MODES
from transitions15 import targets


def load(prefix, keys, baseline):
    models = {k: np.load(DEST / f"{prefix}-{k}.npy") for k in keys}
    models["control"] = np.load(DEST / f"{baseline}-partial-partial.npy")
    for a in models.values():
        assert a.shape == (3, 12396, 3) and (a >= 0).all()
        np.testing.assert_allclose(a.sum(-1), 1, atol=1e-5)
    return models


def main(mode):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    states, idx = targets(frame, h, r)
    linked = idx[: len(y)] >= 0
    losses = (states[: len(y)][linked] == 0).reshape(-1, 2, 5, 2).sum(2)
    a, b = np.sign(losses[:, 1] - losses[:, 0]).T
    np.testing.assert_array_equal(b + 1, y[linked])
    group = np.select(
        [(a == 0) & (b == 0), a == 0, b == 0, a == b],
        ["stable_both", "late", "restored", "persistent"],
        default="reversed",
    )
    assert (group == "late").sum() == 1357
    w = weights(d[linked])
    blocks = {"first": load("timing", MODES, "equal")}
    if mode in ("actor", "compactactor"):
        from actor15 import MODES as ACTORS

        blocks["first"] = load(mode, ACTORS, "equal")
    elif mode == "clipmatch":
        from clipmatch15 import MODES as CLIPS

        blocks["first"] = load("clipmatch", CLIPS, "equal")
    elif mode == "retrieval":
        from retrieval15 import MODES as RETRIEVAL

        blocks["first"] = load("retrieval", RETRIEVAL, "equal")
    elif mode == "movecontext":
        from movecontext15 import MODES as CONTEXT

        blocks["first"] = load("movecontext", CONTEXT, "equal")
    elif mode == "factorstate":
        from factorstate15 import MODES as FACTORS

        blocks["first"] = load("factorstate", FACTORS, "equal")
    elif mode == "curriculum":
        from curriculum15 import MODES as SCHEDULES

        blocks["first"] = load("curriculum", SCHEDULES, "equal")
    elif mode == "health":
        from health15 import MODES as HEALTH

        blocks["first"] = load("health", HEALTH, "equal")
    elif mode == "dense":
        from dense15 import MODES as DENSE

        blocks["first"].update(load("dense", DENSE, "equal"))
    elif mode == "countpath":
        blocks["first"].update(load("countpath", PATHS, "equal"))
    elif mode == "onset":
        blocks["first"].update(load("onset", ONSET, "equal"))
    elif mode == "latepair":
        blocks["first"].update(load("latepair", LATE, "equal"))
    elif mode == "interval":
        blocks["first"].update(load("interval", INTERVALS, "equal"))
    elif mode == "splittime":
        blocks["first"].update(load("splittime", SPLITS, "equal"))
    elif mode in ("repeattiming", "repeatsplit"):
        blocks["second"] = load("repeattiming", MODES, "repeatequal")
        if mode == "repeatsplit":
            blocks["first"].update(load("splittime", SPLITS, "equal"))
            blocks["second"].update(load("repeatsplit", SPLITS, "repeatequal"))
        blocks["six"] = {k: np.concatenate((v, blocks["second"][k])) for k, v in blocks["first"].items()}
        np.testing.assert_allclose(blocks["six"]["control"], np.load(DEST / "refitfine-partial.npy"), atol=1e-6, rtol=0)
    else:
        assert mode == "firsttiming"
    old = construct(m["candidate"])["both"]
    valid = y < 3
    metrics = []
    endpoints = []
    paths = []
    for name, models in blocks.items():
        out = {k: update(old, v[:, :, [0, 2]].sum(2)) for k, v in models.items()}
        probs = {k: change(p) for k, p in out.items()}
        metrics.append(
            contrasts(d[valid], (y[valid] != 1).astype(int), {k: q[valid] for k, q in probs.items()}).assign(block=name)
        )
        for k, p in out.items():
            if k != "control":
                endpoints.append(
                    summary(d, y, {**m["candidate"], "endpoint": out["control"]}, p).assign(block=name, recipe=k)
                )
            q = probs[k][linked]
            error = (b != 0) - q
            gain = ((b != 0) - probs["control"][linked]) ** 2 - error**2
            for key in np.unique(group):
                use = group == key
                wt = w[use] / w[use].sum()
                paths.append(
                    dict(
                        block=name,
                        recipe=k,
                        path=key,
                        windows=use.sum(),
                        flagged=wt @ (q[use] > 0.5),
                        brier=wt @ error[use] ** 2,
                        gain=wt @ gain[use],
                        contribution=w[use] @ gain[use],
                    )
                )
    for key, table in [
        ("endpoint", pd.concat(endpoints)),
        ("change", pd.concat(metrics)),
        ("paths", pd.DataFrame(paths)),
    ]:
        table.to_csv(DEST / f"{mode}_{key}.csv", index=False)
        if key == "paths":
            print(table.query("block==@name and path=='late'").round(6).to_string(index=False))
        else:
            print(
                table.query("block==@name")
                .filter(items=["recipe", "brier", "candidate", "gain", "lower", "upper", "improved"])
                .round(6)
                .to_string(index=False)
            )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "repeattiming")
