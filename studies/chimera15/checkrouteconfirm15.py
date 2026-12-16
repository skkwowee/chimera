"""Replicate the individual route adjustment and compare simultaneous substitutions."""

import sys

import numpy as np
import pandas as pd
import torch
from candidate15 import construct
from checksubstitute15 import interval
from routeconfirm15 import MODES, perturb
from sixscene15 import update
from substitute15 import alter
from swing15 import DEST, load_forecasts, weights


def check():
    x = torch.randn(8, 17, 10, 76)
    torch.testing.assert_close(perturb(x, "routes"), alter(x, "routes"))
    for mode in MODES:
        a = perturb(x, mode)
        torch.testing.assert_close(a[:, -1], x[:, -1])
        torch.testing.assert_close(a[..., :31], x[..., :31])
        torch.testing.assert_close(a[..., 35:], x[..., 35:])
        assert not torch.equal(x, a)
    for left, right in [("team", "opponent"), ("nearest", "mean")]:
        torch.testing.assert_close(perturb(perturb(x, left), right), alter(x, "routes"))
    print("Route masks checked")


def main():
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, truth = development()
    np.testing.assert_array_equal(y, truth[: len(d)])
    live = h[: len(d), -1, :, 5] > 0
    full = live.all(1)
    base = construct(m["candidate"])["both"]
    a = np.load(DEST / "routeconfirm-partial.npy")[:, :, [0, 2]].sum(2)
    alt = np.load(DEST / "routeconfirm-altered.npy").astype(float)
    assert alt.shape == (6, len(d), len(MODES), 11) and alt.min() >= 0 and alt.max() <= 1.00001

    def loss(p):
        return ((update(base, p) - np.eye(5)[y]) ** 2).sum(1)

    def blocks(p):
        return np.stack(
            [loss(p[ix]) for ix in [slice(None), slice(3), slice(3, None), *[slice(i, i + 1) for i in range(6)]]]
        )

    scores = {"intact": blocks(a)}
    clipping = {}
    for j, mode in enumerate(MODES):
        p = alt[:, :, j]
        shifts = (a[:, :, None] - p[:, :, :10]) * live
        for kind, amount in [("individual", shifts.sum(2)), ("simultaneous", a - p[:, :, 10])]:
            key = mode + "_" + kind
            raw = a + 0.5 * amount
            clipping[key] = ((raw < 0) | (raw > 1)).mean(0)
            scores[key] = blocks(raw.clip(0, 1))
    rows = []
    global_w = weights(d)
    for group, mask in [("all", np.ones(len(d), bool)), ("ten", full), ("reduced", ~full)]:
        sub = d[mask]
        w = weights(sub)
        for ctrl, key in [("intact", k) for k in clipping] + [
            (mode + "_simultaneous", mode + "_individual") for mode in MODES
        ]:
            delta = (scores[ctrl] - scores[key])[:, mask]
            gain = delta @ w
            rows.append(
                dict(
                    group=group,
                    control=ctrl,
                    recipe=key,
                    reference=w @ scores[ctrl][0, mask],
                    brier=w @ scores[key][0, mask],
                    global_gain=global_w[mask] @ delta[0],
                    clip=w @ clipping[key][mask],
                    first=gain[1],
                    second=gain[2],
                    wins=(gain[3:] > 0).sum(),
                    **interval(sub, w, delta[0]),
                )
            )
    table = pd.DataFrame(rows)
    by = table.pivot(index=["control", "recipe"], columns="group", values="global_gain")
    np.testing.assert_allclose(by["all"], by.ten + by.reduced, atol=1e-10)
    print(table[table.group == "all"].sort_values("gain", ascending=False).round(6).to_string(index=False))
    table.to_csv(DEST / "routeconfirm_team.csv", index=False)


if __name__ == "__main__":
    check()
    if "--test" not in sys.argv:
        main()
