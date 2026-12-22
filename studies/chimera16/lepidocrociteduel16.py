"""Lepidocrocite. Stress test the single-death forecast.

After observing underestimation in the replay lists, take the
highest reciprocal pair at the same quarter-second clock. Put
a lower bound on the probability both die, given fixed marginals.
Minimum moves the entire surplus in both deaths to single deaths,
removing the same amount from neither. Allow either player to
take nonlethal damage. Identity discounts the move by the two
conditional probabilities of first damage from this counterpart
given a gun death. Half applies half the maximum change.

These are bounds and probes, not impossibility statements. Both
players may fall to others. First per round on the high subset
is the first qualifying reading regardless of model. All results
reuse development data, including the data that prompted this
follow-up. Series intervals ignore selection and refitting.
"""

import numpy as np
import pandas as pd
from lepidocrocitescore16 import (
    FILE,
    OUT,
    TEMPO,
    assess_one,
    development,
    injury,
    match,
    order,
    person,
    projected,
    read,
    selected,
)


def move(p, mass):
    v = p.copy()
    v[:, 0] -= mass
    v[:, 1:3] += mass[:, None]
    v[:, 3] -= mass
    assert v.min() > -1e-7
    return v


def collapse(q):
    return np.c_[q[:, :3, :3].sum((1, 2)), q[:, 3, :3].sum(1), q[:, :3, 3].sum(1), q[:, 3, 3]]


def main():
    z = read()
    m = z["dt"] == 16
    y = person(injury(z)[0][m])["lost"]
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    rows = []
    for s in ("strict", "teams", "maps"):
        tempo = selected(TEMPO, z, s, m, ["tempo"])["tempo"]
        cross = selected(FILE, z, s, m, ["context"])["context"][:, 160:].reshape(-1, 25, 3, 3)
        a, mutual, _, _ = projected(tempo)
        seq = order(mutual)[:, :1]
        table, prior = match(a, seq, cross)
        context = collapse(table[:, 0])
        base = collapse(prior[:, 0])
        mass = np.minimum(context[:, 0], context[:, 3])
        chance = mutual.max(1) / base[:, 3].clip(1e-12)
        assert chance.max() < 1.000001
        old = move(base, np.minimum(prior[:, 0, 0, 0], mutual.max(1)))
        q = dict(
            context=context,
            product=base,
            corrected=old,
            minimum=move(context, mass),
            identity=move(context, mass * chance),
            half=move(context, mass * 0.5),
        )
        row = np.arange(len(y))
        k = seq[:, 0]
        actual = np.eye(4)[(y[row, k // 5] + 2 * y[row, 5 + k % 5]).astype(int)]
        for v in q.values():
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
            np.testing.assert_allclose(v[:, 1:3] + v[:, 3:], base[:, 1:3] + base[:, 3:], atol=1e-6)
        h = mutual.max(1) >= 0.02
        for tag, ok in (("high", h), ("other", ~h)):
            for task, fn in (("pair", lambda p: p), ("one", lambda p: p[:, 1:3].sum(1)), ("both", lambda p: p[:, 3])):
                for ref in ("context", "identity"):
                    assess_one(rows, here, fr, s, ok, tag, task, fn(actual), {k: fn(v) for k, v in q.items()}, ref)
        print(
            s, h.sum(), {k: round(float(((v[h] - actual[h]) ** 2).sum(1).mean()), 6) for k, v in q.items()}, flush=True
        )
    pd.DataFrame(rows).to_csv(OUT / "lepidocrociteduel.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
