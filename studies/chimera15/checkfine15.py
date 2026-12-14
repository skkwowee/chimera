"""Score identity, pair dependencies, and conditional count targets against matched fits."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from coupled15 import MODES
from integrate15 import summary
from matchedplayers15 import compare
from robust15 import omit, outcomes
from sixscene15 import change, predictions, update
from swing15 import DEST, load_forecasts


def partial():
    return np.concatenate([np.load(DEST / f"{k}-partial-partial.npy") for k in ("equal", "repeatequal")])


def run(prefix):
    d, y, m = load_forecasts()
    ref = m["candidate"]
    valid = y < 3
    old = construct(ref)["both"]
    names = {
        "jointcount": ("both", "halfcount", "exactcount"),
        "coupled": MODES,
        "fineplayer": ("partial", "shuffle", "marginalstatus", "noaux"),
    }[prefix]
    models = {k: np.load(DEST / f"{prefix}-{k}.npy") for k in names}
    if prefix == "fineplayer":
        np.testing.assert_allclose(models["partial"], partial(), rtol=0, atol=1e-6)
    else:
        models["partial"] = partial()[:3]
    if prefix == "jointcount":
        models["full"] = np.load(DEST / "equal-full-full.npy")
    control = "independentpair" if prefix == "coupled" else "partial"
    standalone = {}
    outputs = {}
    for key, a in models.items():
        assert a.shape == models[control].shape and a.shape[1:] == (len(d), 3) and (a >= 0).all()
        np.testing.assert_allclose(a.sum(2), 1, atol=1e-5)
        q = a[:, :, [0, 2]].sum(2)
        outputs[key] = update(old, q)
        standalone[key] = q.mean(0)[valid]
    results = []
    for key, a in outputs.items():
        if key != control:
            results.append(
                summary(d, y, {**ref, "endpoint": outputs[control]}, a).assign(recipe=key, reference=control)
            )
    endpoint = pd.concat(results, ignore_index=True)
    changes = pd.concat(
        [
            contrasts(d[valid], (y[valid] != 1).astype(int), p, control).assign(task=name, reference=control)
            for name, p in [("standalone", standalone), ("blend", {k: change(v)[valid] for k, v in outputs.items()})]
        ]
    )
    endpoint.to_csv(DEST / f"{prefix}_endpoint.csv", index=False)
    changes.to_csv(DEST / f"{prefix}_change.csv", index=False)
    print(endpoint[["recipe", "candidate", "gain", "lower", "upper", "improved"]].round(6))
    print(changes[["task", "recipe", "brier", "gain", "lower", "upper", "improved"]].round(6))
    if prefix != "jointcount":
        players = {k: np.load(DEST / f"{prefix}-players-{k}.npy")[valid] for k in names}
        for a in players.values():
            np.testing.assert_allclose(a.sum(-1), 1, atol=1e-6)
        rows = [
            compare({"reference": players[control], "variant": players[k]}).assign(recipe=k, control=control)
            for k in names
            if k != control
        ]
        result = pd.concat(rows, ignore_index=True).rename(columns={"improved": "reference_wins"})
        result.to_csv(DEST / f"{prefix}_players.csv", index=False)
        print(result.query("task=='movement' and subset!='route'").round(5).to_string(index=False))


def audit():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    old = construct(ref)["both"]
    models = {
        "pool18": ref["endpoint"].astype(float),
        "six": update(old, predictions()),
        "partial": update(old, partial()[:, :, [0, 2]].sum(2)),
    }
    losses = {k: outcomes(p, y, ref if k == "pool18" else None) for k, p in models.items()}
    t = omit(d, y, losses, "partial", ("pool18", "six")).query("task!='direction'")
    t.to_csv(DEST / "fine_omit.csv", index=False)
    print(t[["task", "reference", "omit", "positive", "groups", "minimum"]].round(6))
    print(summary(d, y, ref, models["partial"]).to_string(index=False))


if __name__ == "__main__":
    audit()
    for name in sys.argv[1:] or ["jointcount", "fineplayer", "coupled"]:
        run(name)
