"""Price the specific victim of first damage at kill +16. Development only."""

import numpy as np
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import compare
from worlddamagepath16 import main as run


def value(
    rows,
    split,
    meta,
    g,
    use,
    x,
    live,
    u,
    s,
    v,
    actor,
    data,
    index,
    first,
    death,
    sign,
    total,
    fields,
    winner,
    prob,
    conv,
    y,
    wins,
):
    swap = index[u, s, rotate(live)[u, v]]
    np.testing.assert_array_equal(np.sort(swap), np.arange(len(u)))
    group = u * 10 + s

    def pool(z):
        return np.bincount(group, z)[group]

    size = pool(np.ones(len(u)))

    def center(z):
        return z - pool(z) / size

    hp = x[u, v, 5] / 100
    role = v == actor[u]
    # Defenders other than v with a screened line and aim toward s.
    line, aim = data["flash"][:, 2:].T
    support = pool(line) - line
    cover = pool(aim) - aim
    np.testing.assert_allclose(size, live.reshape(len(g), 2, 5).sum(2)[u, v // 5])
    detail = np.c_[hp, role, support, cover]
    relative = np.column_stack([center(z) for z in detail.T])
    np.testing.assert_allclose(relative[size == 1], 0, atol=1e-9)
    losses = dict(direct=wins["direct"], side=wins["flash"])

    def model(name, features, only_death=False):
        values = np.c_[np.ones(len(u)), features] * sign[:, None]
        hit = values[:, :1] if only_death else values
        observed = np.column_stack([total(first * z) for z in hit.T] + [total(death * z) for z in values.T])
        coef = winner(np.c_[fields, observed])
        k = fields.shape[1]
        j = k + hit.shape[1]
        raw = (fields * coef[:, :k]).sum(1)
        quiet = expit(raw)
        edge = raw[u] + (hit * coef[u, k:j]).sum(1)
        event = expit(edge)
        lethal = expit(edge + (values * coef[u, j:]).sum(1))

        def score(label, p, c):
            pred = quiet + total(p * (event - quiet[u]) + p * c * (lethal - event))
            assert ((pred >= 0) & (pred <= 1)).all()
            losses[label] = ((pred - y) ** 2)[:, None]

        score(name, prob, conv)
        score(name + "Swap", prob[swap], conv[swap])
        losses[name + "Zero"] = ((quiet - y) ** 2)[:, None]
        # Uniform victim assignment holds shooter, total damage and fatal mass fixed.
        avg = pool(prob) / size
        score(name + "Mean", avg, pool(prob * conv) / pool(prob).clip(1e-15))

    model("hp", relative[:, :1])
    model("role", relative[:, 1:2])
    model("support", relative[:, 2:])
    model("relative", relative)
    model("absolute", detail)
    model("fatal", relative, True)
    tests = [
        (name, k)
        for name in ["hp", "role", "support", "relative", "absolute", "fatal"]
        for k in ["side", "direct", name + "Swap", name + "Mean", name + "Zero"]
    ]
    compare(rows, meta, g, use, 16, "victim", split, losses, tests, ["winner"])


if __name__ == "__main__":
    run(value, "worlddamagevalue16")
