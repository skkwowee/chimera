"""Return damage within one second of first damage, deadline checks and round value. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddamagerescue16 import OUT, compare, core, development, run, study, targets


def extended(
    rows,
    split,
    meta,
    g,
    use,
    tick,
    u,
    s,
    v,
    first,
    who,
    lead,
    fields,
    winner,
    sign,
    total,
    prob,
    y,
    wins,
    pool,
    truth,
    risks,
    counts,
):
    old, prev = targets(tick, u, s, v, first)
    np.testing.assert_array_equal(old[old != -1], who[old != -1])
    np.testing.assert_array_equal(prev, np.where(lead <= 1, lead, 0))
    d = development()[0].iloc[core()["r"]].reset_index(drop=True)
    end = np.zeros(len(tick))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        if not (who[ix] >= 0).any():
            continue
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as f:
            end[ix] = f["rounds"][d["round"].to_numpy()[ix] - 1, 1]
    event = who >= 0
    assert (tick[event] + 64 * lead[event] <= end[event]).all()
    counts.append(
        dict(
            split=split,
            reads=use.sum(),
            hits=total(first)[use].sum(),
            old=(use & (old >= 0)).sum(),
            new=(use & event).sum(),
            extra=(use & (lead > 1)).sum(),
            ties=(use & (who == -2)).sum(),
        )
    )
    # Compare first hit alone to first hit plus teammate response. No independence assumption about deaths.
    observed = total(first * sign)
    response = total(sign * pool(truth))
    assert (abs(response) == event).all()

    def loss(p):
        assert ((p >= 0) & (p <= 1)).all()
        return ((p - y) ** 2)[:, None]

    scores = {"direct": wins["direct"], "fatal": wins["flash"]}
    co = winner(np.c_[fields, observed])
    raw = (fields * co[:, :-1]).sum(1)
    scores["first"] = loss(expit(raw) + total(prob * (expit(raw[u] + sign * co[u, -1]) - expit(raw[u]))))
    co = winner(np.c_[fields, observed, response])
    raw = (fields * co[:, :-2]).sum(1)
    hit = raw[u] + sign * co[u, -2]
    base = expit(raw) + total(prob * (expit(hit) - expit(raw[u])))
    change = expit(hit + sign * co[u, -1]) - expit(hit)
    scores["off"] = loss(base)
    for name, risk in risks.items():
        scores[name] = loss(base + total(prob * pool(risk) * change))
    np.testing.assert_allclose(scores["cover"], scores["swap"], atol=1e-10)
    compare(
        rows,
        meta,
        g,
        use,
        0,
        "round",
        split,
        scores,
        [("helper", k) for k in ["first", "direct", "fatal", "off", "duel", "cover"]],
        ["winner"],
    )
    print(counts[-1], flush=True)


if __name__ == "__main__":
    audit = []
    counts = []
    run(
        partial(study, audit=audit, extended=partial(extended, counts=counts)),
        "worlddamageafter16",
        sequence=True,
        offset=0,
        at_kill=True,
    )
    for name, records in [("calls", audit), ("counts", counts)]:
        pd.DataFrame(records).to_csv(OUT / f"worlddamageafter16_{name}.csv", index=False, float_format="%.10f")
